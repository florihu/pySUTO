"""
ratio.py
========
Two ratio-style builders that share enough implementation surface to live
together:

* :class:`RatioConstraintBuilder` — Type-3 soft equality: r·a_i − a_j = 0.
* :class:`RatioBoundBuilder`      — Type-4 ratio-bounds: l ≤ a_i / a_j ≤ u.
"""

from __future__ import annotations

import os

import numpy as np

from pysuto.logging import get_logger
from pysuto.relation.param_relation import (
    ParamRelationResolver,
    expand_edge_index,
)
from pysuto.relation.params import read_params
from pysuto.relation.ratio_relation import agg_buckets, ratio_relation
from pysuto.relation.relation import Relation

from .activation import RatioSigma
from .base import BaseConstraintBuilder, ConstraintBlock
from .emit import emit
from .naming import SENSE_LE, TYPE_RATIO, _safe, render_edge

_log = get_logger(__name__)


# The param_types each builder reads. The stripping ratio gets no band: its equality row
# WR = k·Ore already ties WR to Ore (ADR 0038), and [value_min, value_max] is the
# uncertainty band of k, reported beside the flow, not a bound — so RatioBoundBuilder
# does not accept it.
ACCEPTS_EQ = frozenset({"concentration", "efficiency", "stripping_ratio", "stock_bound",
                        "scrap_share"})
ACCEPTS_BOUND = ACCEPTS_EQ - {"stripping_ratio"}

# Net-stock bands are centred at 0 (value_nominal=0) with a symmetric ±p95 half-band
# (value_max). Read that half-band as the ratio-space σ_r via p95 ≈ Z95·σ, treating
# the net-change/throughput ratio as ~N(0, σ). See plan A2 / docs/rep.
Z95_STOCK = 1.645


def _decode_edge(ei_exp_idx, eid: int) -> dict:
    """Decoded (sector/region from→to + valuation + time) for one edge_id.

    ``ei_exp_idx`` is :func:`expand_edge_index` output indexed by ``edge_id``.
    """
    r = ei_exp_idx.loc[eid]
    return {
        "sector_from": str(r["sector_from"]),
        "region_from": str(r["region_from"]),
        "sector_to":   str(r["sector_to"]),
        "region_to":   str(r["region_to"]),
        "valuation":   str(r["valuation"]),
        "time":        str(r["time"]),
    }


def _ratio_struct_cols(num: dict, denom: dict) -> dict:
    """row_meta num_*/denom_* columns from two decoded edges."""
    return {
        "num_sector_from":   num["sector_from"], "num_region_from": num["region_from"],
        "num_sector_to":     num["sector_to"],   "num_region_to":   num["region_to"],
        "num_valuation":     num["valuation"],
        "denom_sector_from": denom["sector_from"], "denom_region_from": denom["region_from"],
        "denom_sector_to":   denom["sector_to"],   "denom_region_to":   denom["region_to"],
        "denom_valuation":   denom["valuation"],
    }


def _relative_sigma(sigma: float, r: float, param_id: str | None) -> float:
    """σ in ratio units (``ParamRow.sigma``) → the relative σ_r = σ/|r|.

    At a prior that sits on the ratio the symmetric scale
    ``max(Σ|a₀,num|, |r|·Σ|a₀,denom|)`` is |r|·Σ|a₀,denom|, so only σ/|r| gives the
    linearised σ_c = σ·Σ|a₀,denom|. A stated-exact ratio (σ = 0) is relative 0 at
    any r, so a zero ratio stated as exact (the ``concwruse`` shape) keeps the
    floor; a zero ratio with σ > 0 has no relative σ and raises.
    """
    if sigma == 0.0:
        return 0.0
    if r == 0.0:
        raise ValueError(
            f"RatioConstraintBuilder: param {param_id!r} has value_nominal = 0 with "
            f"σ = {sigma} — a zero ratio has no relative σ."
        )
    return sigma / abs(r)


class RatioConstraintBuilder(BaseConstraintBuilder):
    """Build soft equality ratio constraints: a_i − r · a_j = ε_k.

    Loaded from the same params CSV schema as ParamSource.
    The CSV uncertainty modes (sd / min_max / pedigree) state σ in *ratio units*;
    :meth:`from_csv` divides it by ``|r|`` into the *relative* σ_r each pair carries
    and ``RatioSigma`` (``pysuto.constraints.activation``) rescales that to flow
    space in each year symmetrically
    (Gauss–Newton linearization of the log-ratio error model at the prior, where
    σ_log = σ/r)::

        σ_c = max(σ_r, sigma_rel_floor) · max(Σ|a₀,num|, |r|·Σ|a₀,denom|, scale_abs_floor)

    Net-stock rows (``scale_mode="denominator"``, r = 0) keep σ_r in ratio units:
    their scale is the denominator alone, which the ratio is already relative to.

    Parameters
    ----------
    pairs : list
        Ratio ``Relation`` objects (numerator edges first, ``n_num`` of them;
        denominator coefficients −r; ``sigma`` = relative σ_r = ``σ/|r|``, in ratio
        units on ``scale_mode="denominator"`` rows).
    sigma_rel_floor : float
        Lower bound on σ_r (caps ``|z|`` at 1/floor on a 100 % ratio violation).
    scale_abs_floor : float
        Lower bound on the flow-space scale (tonnage), so both-zero-prior pairs keep
        a finite σ_c.
    hard : bool, default False
        Emit hard equalities (``σ_c = 0``) instead of soft rows — for a relation that
        defines an edge nothing else observes (the stripping ratio of the waste-rock
        satellite, ADR 0038).
    """

    def __init__(self, pairs: list[Relation],
                 sigma_rel_floor: float,
                 scale_abs_floor: float,
                 hard: bool = False):
        self._pairs = pairs
        self._hard = bool(hard)
        self._sigma_rel_floor = float(sigma_rel_floor)
        self._scale_abs_floor = float(scale_abs_floor)

    @classmethod
    def from_csv(
        cls,
        path: str,
        acc_struct,
        mask: str | None = None,
        *,
        sigma_rel_floor: float,
        scale_abs_floor: float,
        hard: bool = False,
        covered: np.ndarray | None = None,
    ) -> "RatioConstraintBuilder":
        """Load the pairs from a params CSV (same schema as ParamSource.from_params).

        Resolves A→B edge pairs and computes the relative ``σ_r = σ/|r|`` from
        ``unc_type`` (σ in ratio units, as ``ParamRow.sigma`` returns it).

        Parameters
        ----------
        path : str
            The params CSV.
        acc_struct : AccountingStructure
            The structure the selectors are resolved against.
        mask : str or None, default None
            The name of a mask in ``acc_struct.masks``. Pairs where either edge falls
            outside the mask are dropped. ``None`` applies no mask.
        sigma_rel_floor : float
            Lower bound on σ_r.
        scale_abs_floor : float
            Lower bound on the flow-space scale.
        hard : bool, default False
            Emit hard equalities instead of soft rows.
        covered : numpy.ndarray or None, default None
            Per-edge feed coverage (``agg_result.coverage``). A net-stock row
            (``param_type == "stock_bound"``) is centred at zero, so where a feed
            reports its stock-change leg (the numerator, b side) it would pull that
            report toward zero: no row is emitted there (ADR 0040 am.). ``None``
            suppresses no row.

        Returns
        -------
        RatioConstraintBuilder
            The builder holding the pairs.

        Raises
        ------
        ValueError
            If a row has a zero ratio with σ > 0, or is a soft row with no σ rule
            (``unc_type`` empty).
        """
        resolver = ParamRelationResolver(acc_struct)
        ei_idx = expand_edge_index(acc_struct.edge_index, acc_struct.node_index).set_index("edge_id")

        if mask is not None:
            if mask not in acc_struct.masks:
                raise ValueError(
                    f"RatioConstraintBuilder(mask={mask!r}): mask not in "
                    f"acc_struct.masks. Available: {sorted(acc_struct.masks)}"
                )
            scope = acc_struct.masks[mask]
        else:
            scope = None

        pairs = []
        n_no_nominal = 0
        for row in read_params(path, ACCEPTS_EQ):
            nominal = row.value_nominal
            if np.isnan(nominal):
                n_no_nominal += 1
                continue
            param_id = row.param_id or None
            # Net-stock bands (param_type=="stock_bound", nominal r=0, centred at 0):
            # read the symmetric ±p95 half-band (value_max) as the ratio-space σ_r and
            # tag scale_mode="denominator" so RatioSigma scales σ_c off the THROUGHPUT
            # denominator (|r|·den = 0 here would otherwise collapse it to the abs floor
            # → quasi-hard). All other ratios keep the CSV unc modes + symmetric scale.
            is_stock = row.param_type == "stock_bound"
            if is_stock:
                vmax = row.value_max
                if np.isnan(vmax) and not hard:
                    raise ValueError(
                        f"RatioConstraintBuilder: stock_bound param {param_id!r} has no "
                        f"value_max — its σ_r would be 0 (a stated-exact net stock), "
                        f"only the sigma_rel_floor.")
                sigma = abs(vmax) / Z95_STOCK if not np.isnan(vmax) else 0.0
                scale_mode = "denominator"
            else:
                # a hard row carries σ_c = 0 whatever σ is; a soft row needs a σ rule
                sigma = 0.0 if hard else _relative_sigma(row.sigma(), nominal, param_id)
                scale_mode = "symmetric"
            # a zero-centred net-stock row has no place on a reported stock-change leg (#98)
            skip_reported = is_stock and covered is not None

            # A user param_id, if present, becomes the grammar `variant` slot
            # (underscore-free); otherwise the ratio variant is "ratioeq".
            variant  = _safe(param_id, field="param_id") if param_id else "ratioeq"

            # agg rows pool every matched a-side edge against every matched
            # b-side edge per (region_to, time, valuation) bucket → one soft row
            #   Σ b − r·Σ a = ε   (pooled denominator; set-scoped).
            if row.agg:
                buckets, asz, bsz = agg_buckets(row, acc_struct, scope)
                if not buckets:
                    _log.warning(
                        "RatioConstraintBuilder %s: agg row had no overlapping "
                        "(region, time, valuation) buckets (a=%d b=%d) — skipped",
                        variant, asz, bsz,
                    )
                    continue
                for bk in buckets:
                    if skip_reported and covered[bk["b_edges"]].any():
                        continue
                    # Σ b (coeff +1) − r·Σ a (coeff −r) into one row; set-scoped, so
                    # num_*/denom_* stay None (no single numerator/denominator edge).
                    # The bucket's region is the row's group key and is carried as a
                    # column, so the cross-year identity never needs the id.
                    pairs.append(ratio_relation(
                        bk["b_edges"], bk["a_edges"], nominal,
                        variant      = variant,
                        specs        = (_safe(bk["region"], field="region"), bk["valuation"]),
                        time         = bk["time"],
                        valuation    = bk["valuation"],
                        hard         = hard,
                        sigma        = sigma,
                        scale_mode   = scale_mode,
                        meta         = {"region": bk["region"]},
                        agg          = True,
                        source       = param_id or "",
                    ))
                continue

            for r in resolver.resolve_row(row):
                if scope is not None and not (scope[r.a_edge_id] and scope[r.b_edge_id]):
                    continue
                if skip_reported and covered[r.b_edge_id]:
                    continue
                # edge b (coeff +1) is the numerator; edge a (coeff −r) the denom.
                num   = _decode_edge(ei_idx, r.b_edge_id)
                denom = _decode_edge(ei_idx, r.a_edge_id)
                if is_stock and num["valuation"] != denom["valuation"]:
                    raise ValueError(
                        f"RatioConstraintBuilder: stock_bound param {param_id!r} pairs a "
                        f"{num['valuation']} numerator with a {denom['valuation']} "
                        f"denominator — its σ_c (ratio σ × Σ|a₀,denom|) would be in the "
                        f"denominator's unit while the row is in the numerator's.")
                pairs.append(ratio_relation(
                    [r.b_edge_id], [r.a_edge_id], nominal,
                    variant      = variant,
                    specs        = (
                        render_edge(num["sector_from"], num["region_from"],
                                    num["sector_to"], num["region_to"]),
                        render_edge(denom["sector_from"], denom["region_from"],
                                    denom["sector_to"], denom["region_to"]),
                        num["valuation"], denom["valuation"],
                    ),
                    time         = num["time"],
                    valuation    = num["valuation"],
                    hard         = hard,
                    sigma        = sigma,
                    scale_mode   = scale_mode,
                    meta         = _ratio_struct_cols(num, denom),
                    source       = param_id or "",
                ))

        if n_no_nominal:
            _log.info("RatioConstraintBuilder: %d param row(s) without value_nominal "
                      "skipped", n_no_nominal)
        _log.info("RatioConstraintBuilder: %d pairs from %s", len(pairs), os.path.basename(path))
        return cls(pairs, sigma_rel_floor=sigma_rel_floor, scale_abs_floor=scale_abs_floor,
                   hard=hard)

    def build(self, acc_struct) -> ConstraintBlock:
        """Build the rows of the pairs.

        A soft row takes its σ_c from the prior in each year
        (``RatioSigma``) and is switched off in the
        other years; a hard equality holds in every year's solve it appears in (its edges
        are year-local), like the mass balances: no σ scaling, no switch-off.

        Parameters
        ----------
        acc_struct : AccountingStructure
            The structure the rows are emitted for.

        Returns
        -------
        ConstraintBlock
            The rows of the pairs.
        """
        if self._hard or not self._pairs:
            block = emit(self._pairs, acc_struct.n_edges)
        else:
            rule = RatioSigma.from_relations(
                self._pairs, self._sigma_rel_floor, self._scale_abs_floor)
            block = emit(self._pairs, acc_struct.n_edges, gated=True, rules=(rule,))
        if self._pairs:
            _log.info("RatioConstraintBuilder.build: %d rows", len(self._pairs))
        return block


# =============================================================================
# RatioBoundBuilder
# =============================================================================

def _band(variant, num_edges, den_edges, bl: float, bu: float, *, time, valuation,
          specs, meta: dict, agg: bool = False, source: str = "") -> list:
    """The band ``bl · Σ den ≤ Σ num ≤ bu · Σ den`` as hard ``le`` relations, the upper
    row first (``a_num − bu·a_den ≤ 0``), then the lower (``−a_num + bl·a_den ≤ 0``);
    a NaN bound gets no row. The bound's coefficient sits on the denominator edges."""
    rels = []
    for direction, num_sign, bound in (("upper", 1.0, bu), ("lower", -1.0, bl)):
        if np.isnan(bound):
            continue
        rels.append(Relation(
            edges        = np.asarray([*den_edges, *num_edges], dtype=np.int64),
            coefficients = np.asarray([-num_sign * bound] * len(den_edges)
                                      + [num_sign] * len(num_edges), dtype=np.float64),
            type         = TYPE_RATIO,
            variant      = variant,
            specs        = (*specs, direction),
            time         = time,
            valuation    = valuation,
            sense        = SENSE_LE,
            hard         = True,
            meta         = {**meta, "bound_dir": direction},
            agg          = agg,
            source       = source,
        ))
    return rels


class RatioBoundBuilder(BaseConstraintBuilder):
    """Build hard ratio bound (le) constraints from the same params CSV.

    For each row with a finite value_min / value_max (the ratio band; bound_lower and
    bound_upper are read by nobody):

    * Upper: ``a_i − r_u · a_j ≤ 0``, the G row is +1 at edge_i and −r_u at edge_j.
    * Lower: ``−a_i + r_l · a_j ≤ 0``, the G row is −1 at edge_i and +r_l at edge_j.

    Parameters
    ----------
    relations : list
        The band rows (hard ``le`` ``Relation`` objects), in row order: per param row and
        (pair | bucket) its upper bound, then its lower bound.
    """

    def __init__(self, relations: list[Relation]):
        self._relations = relations

    @classmethod
    def from_csv(
        cls,
        path: str,
        acc_struct,
        mask: str | None = None,
        kind: str = "unknown",
    ) -> "RatioBoundBuilder":
        """Load the ratio bands from a params CSV.

        Parameters
        ----------
        path : str
            The params CSV.
        acc_struct : AccountingStructure
            The structure the selectors are resolved against.
        mask : str or None, default None
            The name of a mask in ``acc_struct.masks``; ``None`` applies no mask.
        kind : str, default "unknown"
            The ``ratio_kind`` recorded on each row.

        Returns
        -------
        RatioBoundBuilder
            The builder holding the band rows.

        Raises
        ------
        ValueError
            If ``mask`` is not in ``acc_struct.masks``.
        """
        resolver = ParamRelationResolver(acc_struct)

        if mask is not None:
            if mask not in acc_struct.masks:
                raise ValueError(
                    f"RatioBoundBuilder(mask={mask!r}): mask not in "
                    f"acc_struct.masks. Available: {sorted(acc_struct.masks)}"
                )
            scope = acc_struct.masks[mask]
        else:
            scope = None

        ei_idx = expand_edge_index(acc_struct.edge_index, acc_struct.node_index).set_index("edge_id")

        rels = []
        # structural lower bound < 0 ⇔ a signed edge (acc bounds; ADR 0039)
        signed           = np.asarray(acc_struct.bounds.l, dtype=float) < 0.0
        n_signed_skipped = 0
        for row in read_params(path, ACCEPTS_BOUND):
            bl      = row.value_min
            bu      = row.value_max
            if np.isnan(bl) and np.isnan(bu):
                continue
            if not np.isnan(bl) and not np.isnan(bu) and bl > bu:
                raise ValueError(
                    f"RatioBoundBuilder: param {row.param_id!r} has "
                    f"value_min={bl} > value_max={bu} — empty ratio band."
                )

            # A user param_id, if present, becomes the grammar `variant` slot
            # (underscore-free); otherwise the bound variant is "bound".
            param_id = row.param_id or None
            variant  = _safe(param_id, field="param_id") if param_id else "bound"

            if row.agg:
                buckets, asz, bsz = agg_buckets(row, acc_struct, scope)
                if asz == 0 or bsz == 0:
                    _log.warning(
                        "RatioBoundBuilder %s: agg row matched no edges (a=%d b=%d) — skipped",
                        param_id, asz, bsz,
                    )
                    continue
                if not buckets:
                    _log.warning(
                        "RatioBoundBuilder %s: agg row had no overlapping (region, time, "
                        "valuation) buckets between a (%d edges) and b (%d edges) — skipped",
                        param_id, asz, bsz,
                    )
                    continue
                for bk in buckets:
                    # set-scoped: no single edge. Region is in the id (so a shared
                    # variant, e.g. one eff param across regions, stays unique per
                    # (region, valuation, year)) AND in the `region` column, which
                    # is what identifies the row across years; num_*/denom_* stay None.
                    rels += _band(
                        variant, bk["b_edges"], bk["a_edges"], bl, bu,
                        time      = bk["time"],
                        valuation = bk["valuation"],
                        specs     = (_safe(bk["region"], field="region"),
                                     bk["valuation"]),
                        meta      = {"region": bk["region"], "ratio_kind": kind},
                        agg       = True, source = param_id or "")
                continue

            # A one-signed band (bl ≥ 0, or an upper bound alone) is satisfiable
            # for a negative pair only at zero: on a signed edge (structural
            # l < 0 — the stock-change legs) it would forbid the leg's negative
            # half, so no hard band is emitted there; the soft ratio equality
            # carries the ratio (ADR 0041). A band that spans zero (the stock
            # bands, bl < 0) is sign-safe and stays hard.
            one_signed = np.isnan(bl) or bl >= 0.0
            for r in resolver.resolve_row(row):
                if scope is not None and not (scope[r.a_edge_id] and scope[r.b_edge_id]):
                    continue
                if one_signed and (signed[r.a_edge_id] or signed[r.b_edge_id]):
                    n_signed_skipped += 1
                    continue
                num   = _decode_edge(ei_idx, r.b_edge_id)
                denom = _decode_edge(ei_idx, r.a_edge_id)
                rels += _band(
                    variant, [r.b_edge_id], [r.a_edge_id], bl, bu,
                    time      = num["time"],
                    valuation = num["valuation"],
                    specs     = (
                        render_edge(num["sector_from"], num["region_from"],
                                    num["sector_to"], num["region_to"]),
                        render_edge(denom["sector_from"], denom["region_from"],
                                    denom["sector_to"], denom["region_to"]),
                        num["valuation"], denom["valuation"],
                    ),
                    meta      = {**_ratio_struct_cols(num, denom), "ratio_kind": kind},
                    source    = param_id or "")

        n_agg = sum(1 for rel in rels if rel.agg)
        _log.info("RatioBoundBuilder: %d bound rows from %s (%d agg, %d per-pair; "
                  "%d one-signed pairs skipped on signed edges)",
                  len(rels), os.path.basename(path),
                  n_agg, len(rels) - n_agg, n_signed_skipped)
        return cls(rels)

    def build(self, acc_struct) -> ConstraintBlock:
        """Build the band rows, switched off in every year but their own.

        The hard inequality ``A x ≤ BOUND_C_INACTIVE`` of another year's row holds for
        any feasible x.

        Parameters
        ----------
        acc_struct : AccountingStructure
            The structure the rows are emitted for.

        Returns
        -------
        ConstraintBlock
            The band rows.
        """
        block = emit(self._relations, acc_struct.n_edges, gated=True)
        if self._relations:
            _log.info("RatioBoundBuilder.build: %d rows", len(self._relations))
        return block
