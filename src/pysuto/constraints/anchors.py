"""
anchors.py
==========
The Stage 3 anchor families: soft-sum rows that pin a group of edges to the model's own
Stage 2 prior (#145, #26 §3). A case passes its sector labels, valuation and thresholds;
nothing here names a sector of any application. Every sum family is built through
:meth:`SumConstraintBuilder.from_mask_anchor`; the no-data anchor edits σ_a.

* :class:`ScaleTotalRule`, :func:`scale_total_resolver` — the cv of one scale total
  (ADR 0016 provenance classification, ADR 0019 contradicted nodes, ADR 0025 floor).
* :func:`scale_total_anchors` — the supply and use total-output scale totals (ADR 0006).
* :func:`scrap_level_anchors` — the level of an SB feed into a consuming process (ADR 0031).
* :class:`NodataAnchor` — the no-data σ_a anchor and the edges it targets;
  :func:`require_flat_prior`, :func:`pin_mask` — the Stage 2 flag it reads and the
  edges the flat-prior pin takes; :func:`nodata_anchor_exempt`,
  :func:`nodata_exempt_mask` — the per-edge exemption (ADR 0013 and amendments 1, 3).

A scale total is a soft row, not a control total (ADR 0006); the σ floor of the resolver
applies to feed-backed totals only, never globally (ADR 0025).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from pysuto.flow_node_balance import contradicted_flow_nodes
from pysuto.logging import get_logger
from pysuto.relation.param_relation import CONC_ACCEPTS, expand_edge_index
from pysuto.relation.params import read_params

from .sum import SumConstraintBuilder

_log = get_logger(__name__)

# Scale totals are node-scoped, year-locked and unit-coherent.
SCALE_GROUP_KEYS = ("sector_from", "region_from", "time", "valuation")
# A level anchor is grouped on its consuming node, so row_meta.sector is that node.
LEVEL_GROUP_KEYS = ("sector_to", "region_to", "time", "valuation")


@dataclass(frozen=True)
class ScaleTotalRule:
    """The four knobs of one scale-total cv: ``anchor_cv`` (feed-backed groups),
    ``fabricated_cv`` (groups whose feed share is below ``feed_share_observed``) and the
    reporting-resolution ``abs_floor`` (ADR 0016 classification, ADR 0025 floor)."""

    anchor_cv:           float
    fabricated_cv:       float
    feed_share_observed: float
    abs_floor:           float

    def cv(self, feed_share: float, c_abs: float) -> Optional[float]:
        """cv for one scale-total group.

        Fabricated groups (feed share below the threshold) keep ``fabricated_cv``.
        Feed-backed groups get the cv that makes ``cv·|c|`` equal the feeds'
        reporting-resolution floor on small totals, ``max(anchor_cv, floor/|c|)``,
        so σ_c = max(anchor_cv·|c|, floor). ``None`` means "use the builder's
        default cv" (a feed-backed group with |c| = 0 cannot be floored via cv).
        """
        if feed_share < self.feed_share_observed:
            return self.fabricated_cv
        if c_abs <= 0.0:
            return None
        return max(self.anchor_cv, self.abs_floor / c_abs)


def scale_total_resolver(acc, agg_result, rule: ScaleTotalRule, *,
                         unclosed_sectors: tuple = (),
                         unclosed_anchor_cv: Optional[float] = None, logger=None):
    """The scale totals' σ resolver (ADR 0016, 0019, 0025): ``(key_map, edge_ids) ->
    cv`` for ``SumConstraintBuilder.from_mask_anchor``, over ``agg_result``.

    Parameters
    ----------
    acc, agg_result : the accounting structure and the imputed aggregation; the feed
        share of a group reads ``agg_result.coverage`` (GLOSSARY.md "Coverage").
    rule : the :class:`ScaleTotalRule` of the groups' cv.
    unclosed_sectors : flow sectors judged by ``contradicted_flow_nodes`` (ADR 0019).
    unclosed_anchor_cv : the cv of a contradicted node's anchor; ``None`` runs the
        detector only.
    logger : logger of the detector's message (default: this module's).
    """
    logger = logger or _log
    # Provenance-aware σ_c: loosen scale totals whose prior group-sum is
    # fabricated (feed-backed share of Σ|f_agg| < feed_share_observed). Uses
    # agg_result.coverage — the pre-imputation "did any feed observe this
    # edge?" flag (GLOSSARY.md §Coverage), so imputations never count.
    # NaN reads as 0 here (and in from_mask_anchor's nansum); the engine rejects a NaN
    # f_agg, but only after the builders exist.
    f_agg = agg_result.f_agg
    cov   = np.asarray(agg_result.coverage, dtype=bool)
    f_agg_signed = np.nan_to_num(np.asarray(f_agg, dtype=float))
    absf = np.abs(f_agg_signed)

    # ADR 0019: the same detection Stage 2 used to σ-inflate the edges.
    unclosed, _ = contradicted_flow_nodes(acc, agg_result, sectors=unclosed_sectors)
    logger.info("ADR 0019: %d contradicted %s node-year(s) — anchor action: %s",
                len(unclosed), "/".join(unclosed_sectors),
                f"usetotout cv={unclosed_anchor_cv}"
                if unclosed_anchor_cv is not None else "none (detector only)")

    def resolve(key_map, edge_ids):
        # Contradicted node: the outflow anchor loses authority so the hard
        # balance can settle at the reliable inflow prior (ADR 0019).
        if (unclosed_anchor_cv is not None
                and (key_map.get("sector_from"), key_map.get("region_from"),
                     key_map.get("time")) in unclosed):
            return unclosed_anchor_cv
        ids = np.asarray(edge_ids, dtype=np.int64)
        tot = absf[ids].sum()
        if tot <= 0.0:
            return rule.fabricated_cv
        feed_share = absf[ids[cov[ids]]].sum() / tot
        return rule.cv(feed_share, abs(float(f_agg_signed[ids].sum())))
    return resolve


def scale_total_anchors(acc, f_agg, resolver, *, anchor_cv: float, p: float,
                        supply_prefix: str = "supplytotout",
                        use_prefix: str = "usetotout", logger=None) -> list:
    """The supply and the use total-output scale totals, in that order (ADR 0006).

    Every process's and every flow's total-output scale is pinned to the model's own
    Stage 2 prior, ``Σ (group edges) = Σ f_agg``, grouped by
    ``(sector_from, region_from, time, valuation)``:

    * supply total output (Process → Flow useful output): one row per process;
    * use total output (Flow → anything: use and final demand): one row per flow,
      summed over all destinations.

    ``resolver`` is :func:`scale_total_resolver`'s result; ``anchor_cv`` the fallback cv;
    ``p`` the builders' Lp exponent. |c| ≈ 0 groups are dropped by ``from_mask_anchor``.
    """
    (logger or _log).info("Registering SumConstraintBuilder — supply/use total-output "
                          "scale totals")
    ei_exp      = expand_edge_index(acc.edge_index, acc.node_index)
    supply_mask = (ei_exp["entity_from"].eq("Process")
                   & ei_exp["entity_to"].eq("Flow")).to_numpy()
    use_mask    = ei_exp["entity_from"].eq("Flow").to_numpy()
    return [SumConstraintBuilder.from_mask_anchor(
                acc,
                mask          = mask,
                anchor_values = f_agg,
                group_keys    = SCALE_GROUP_KEYS,
                sigma_cv      = anchor_cv,
                id_prefix     = prefix,
                sigma_cv_resolver = resolver,
                p             = p,
            ) for mask, prefix in ((supply_mask, supply_prefix), (use_mask, use_prefix))]


def scrap_level_anchors(acc, f_agg, coverage, resolver, *, source_sector: str,
                        consumers: Mapping[str, str], anchor_cv: float, p: float,
                        logger=None) -> list:
    """Level anchors of a boundary sector's feed into consuming processes (ADR 0031).

    One family per ``consumers`` entry ``{id_prefix: consuming sector}``, in its order.
    A family's edges run ``source_sector → consumer`` in the content valuation
    (``acc.valuation_roles.content``) and are COVERED by a feed (``coverage``), grouped
    by ``(sector_to, region_to, time, valuation)``. The families are registered
    separately so each route is anchored at its own level, not only their sum.

    Content only: the gross twin is derived and carries no information of its own.
    Covered only: a row asserts a level a feed REPORTED, which makes every group
    feed-backed, so the ADR 0025 floor of ``resolver`` applies unconditionally.
    """
    ei_exp  = expand_edge_index(acc.edge_index, acc.node_index)
    content = acc.valuation_roles.content
    cov     = np.asarray(coverage, dtype=bool)
    scope   = ((ei_exp["sector_from"].eq(source_sector)
                & ei_exp["valuation"].eq(content)).to_numpy() & cov)
    masks   = {prefix: scope & ei_exp["sector_to"].eq(sector).to_numpy()
               for prefix, sector in consumers.items()}
    (logger or _log).info("Registering SumConstraintBuilder — scrap-level anchors (%s)",
                          ", ".join(f"{k} {int(m.sum())} edges" for k, m in masks.items()))
    return [SumConstraintBuilder.from_mask_anchor(
                acc,
                mask          = mask,
                anchor_values = f_agg,
                group_keys    = LEVEL_GROUP_KEYS,
                sigma_cv      = anchor_cv,
                id_prefix     = prefix,
                sigma_cv_resolver = resolver,
                p             = p,
            ) for prefix, mask in masks.items()]


def nodata_exempt_mask(acc, exclude_sectors, data_aware_sectors, region_years) -> np.ndarray:
    """Per-edge exemption from the no-data σ anchor (ADR 0013 amendment 3).

    An edge touching ``exclude_sectors`` (either endpoint) is spared, except that
    one touching ``data_aware_sectors`` is spared only where its
    ``(from_region, time)`` is in ``region_years`` — the region-years in which a
    relation actually sets its magnitude. Elsewhere a zero prior means "no flow",
    and the anchor applies. ``region_years`` holds ``(region, time)`` string pairs.
    """
    em = acc.edge_meta
    fs, ts = em["from_sector"].to_numpy(), em["to_sector"].to_numpy()
    spared = np.isin(fs, list(exclude_sectors)) | np.isin(ts, list(exclude_sectors))
    aware = np.isin(fs, list(data_aware_sectors)) | np.isin(ts, list(data_aware_sectors))
    keys = zip(em["from_region"].astype(str), em["time"].astype(str))
    listed = np.fromiter((k in region_years for k in keys), dtype=bool, count=len(em))
    return spared & (~aware | listed)


def nodata_anchor_exempt(acc, params_csv: str, *, param_prefix: str, exclude: tuple,
                         data_aware: tuple, region_key: str = "a_region_from",
                         time_key: str = "a_time", accepts=CONC_ACCEPTS,
                         logger=None) -> tuple:
    """``(mask, n)``: the no-data anchor's per-edge exemption and the number of
    region-years it spares (``(None, 0)`` when ``data_aware`` is empty).

    ADR 0013 amendment 3: edges touching ``exclude`` sectors are spared from the
    no-data σ anchor, but those touching ``data_aware`` sectors only in region-years in
    which a relation sets their magnitude — the region-years of the rows of
    ``params_csv`` whose param id starts with ``param_prefix`` (selector columns
    ``region_key`` and ``time_key``).
    """
    if not data_aware:
        return None, 0
    rows = read_params(params_csv, accepts)
    region_years = {(r.selectors[region_key], r.selectors[time_key])
                    for r in rows if r.param_id.startswith(param_prefix)}
    mask = nodata_exempt_mask(acc, exclude, data_aware, region_years)
    (logger or _log).info("No-data anchor: data-aware sectors spared in %d region-years "
                          "with a relation-set magnitude; %d edges spared in total",
                          len(region_years), int(mask.sum()))
    return mask, len(region_years)


def require_flat_prior(agg_result) -> np.ndarray:
    """The Stage-2 ``flat_prior`` flag of ``agg_result`` as a bool array; raises when
    it has none or has the wrong shape."""
    flat_prior = agg_result.flat_prior
    if flat_prior is None:
        raise ValueError(
            f"imp run {getattr(agg_result, '_imp_run_id', None)!r} carries no "
            f"flat_prior flag (agg_result.npz predates #137): re-run Stage 2 so "
            f"the no-data anchor and the flat-prior pin can read it")
    flat_prior = np.asarray(flat_prior, dtype=bool)
    if flat_prior.shape != agg_result.f_agg.shape:
        raise ValueError(
            f"flat_prior has shape {flat_prior.shape}, expected "
            f"{agg_result.f_agg.shape} (imp run "
            f"{getattr(agg_result, '_imp_run_id', None)!r})")
    return flat_prior


def _nodata_target_mask(flat_prior, acc, exclude_sectors, exempt_mask=None) -> np.ndarray:
    """Boolean mask of no-data ("flat-prior") edges outside an exclusion set.

    A no-data edge is one the last-resort ``FlatPriorImputer`` filled
    (``flat_prior``, the Stage-2 per-edge flag, #137), i.e. it had neither
    feed coverage nor a relation fill. ``exclude_sectors`` spares edges whose
    magnitude is **structurally determined by a fixed ratio / mass balance
    rather than by feed data** — the extraction chain and the SEM residual outputs — for
    which ``a₀ = 0`` means "value comes from the relation", not "no flow".
    Read from the flag, not from σ (Lp regularization and the no-data anchor
    overwrite σ on exactly these edges). A per-edge ``exempt_mask`` replaces the
    sector rule (ADR 0013 amendment 3: the extraction chain is spared only where a
    relation sets its magnitude). See ADR 0013.
    """
    if exempt_mask is not None:
        if exempt_mask.shape != (len(flat_prior),):
            raise ValueError(
                f"no-data anchor exempt mask has shape {exempt_mask.shape}, "
                f"expected ({len(flat_prior)},)")
        is_excluded = exempt_mask
    else:
        em          = acc.edge_meta
        from_sector = em["from_sector"].to_numpy()
        to_sector   = em["to_sector"].to_numpy()
        excl        = np.asarray(exclude_sectors, dtype=object)
        is_excluded = np.isin(from_sector, excl) | np.isin(to_sector, excl)
    return flat_prior & ~is_excluded


def pin_mask(flat_prior, acc, exclude_sectors) -> np.ndarray:
    """The no-data edges outside ``exclude_sectors``: the edges the flat-prior pin sets
    to ``[0, 0]`` (ADR 0013 amendment 1)."""
    return _nodata_target_mask(flat_prior, acc, exclude_sectors)


@dataclass(frozen=True)
class NodataAnchor:
    """The soft magnitude anchor of no-data ("flat-prior") edges (ADR 0013).

    ``cv`` is the anchor's cv (``<= 0`` switches it off), ``abs_floor`` the floor of the
    anchored σ_a, ``exclude_sectors`` the sectors spared from it and ``exempt_mask`` a
    per-edge exemption that replaces the sector rule (ADR 0013 amendment 3).
    """

    cv:              float
    abs_floor:       float
    exclude_sectors: tuple = ()
    exempt_mask:     Optional[np.ndarray] = None

    def target_mask(self, flat_prior, acc) -> np.ndarray:
        """The no-data edges the anchor takes."""
        return _nodata_target_mask(flat_prior, acc, self.exclude_sectors,
                                   exempt_mask=self.exempt_mask)

    def apply(self, a0, sigma_a, acc, flat_prior):
        """Soft magnitude-anchor for no-data ("flat-prior") edges; a new ``sigma_a``.

        Edges with no feed coverage are filled by ``FlatPriorImputer`` with
        ``a₀ = 0`` and a σ whose scale cascade falls back to the *global* flow
        median (≈1e6). That σ is a non-anchor: the prior pull ``(F−0)²/σ² ≈ 0``,
        so the solver uses such edges as free slack and they soak up mass pulled
        through data-free subgraphs (e.g. scrap on the Taiwan/Panama CFR nodes).

        For every no-data edge *outside the extraction front-end* this replaces
        the σ with a sector-appropriate scale
        ``σ = max(abs_floor, cv · median|a₀| of anchored siblings in the same
        (from_sector, valuation))``. The prior mean stays 0, so the now-meaningful
        σ pulls the edge toward its zero seed; a hard mass balance can still force
        genuine flow through at a finite penalty cost (soft anchor, no hard
        infeasibility). The extraction sectors (``Mining/Ore/CO/WR/Tailings``) are
        left untouched because their magnitude is set by a *ratio / mass-balance
        relation* (the stripping ratio ``WR = stripping_ratio·Ore``, the
        CC-conserved ``CO→Ore`` chain), not by the edge's own ``a₀`` (which is 0);
        anchoring it toward zero would fight the relation.
        """
        cv = self.cv
        if cv <= 0:
            return sigma_a

        em          = acc.edge_meta
        from_sector = em["from_sector"].to_numpy()
        valuation   = em["valuation"].to_numpy()

        target = self.target_mask(flat_prior, acc)
        if not target.any():
            _log.info("no-data σ_a anchor (cv=%.2f): 0 edges matched", cv)
            return sigma_a

        # Reference scale per (from_sector, valuation): median |a₀| over the
        # *anchored* siblings (a₀ != 0) in that group. Verified always defined
        # (every no-data sector has anchored siblings); global anchored median
        # is the safety fallback for any empty group.
        anchored = np.abs(a0) > 1e-9
        ref_df = pd.DataFrame({
            "from_sector": from_sector[anchored],
            "valuation":   valuation[anchored],
            "abs_a0":      np.abs(a0)[anchored],
        })
        scale_ref = ref_df.groupby(["from_sector", "valuation"])["abs_a0"].median()
        global_ref = float(np.median(np.abs(a0)[anchored])) if anchored.any() else 1.0

        keys     = list(zip(from_sector[target], valuation[target]))
        ref_vals = scale_ref.reindex(keys).to_numpy()
        ref_vals = np.where(np.isfinite(ref_vals), ref_vals, global_ref)

        new_sigma = np.maximum(self.abs_floor, cv * ref_vals)
        sigma_a = sigma_a.copy()
        sigma_a[target] = new_sigma
        _log.info(
            "no-data σ_a anchor (cv=%.2f): %d edges anchored (excl. %s); "
            "σ_new range [%.3g, %.3g]",
            cv, int(target.sum()), ",".join(self.exclude_sectors),
            float(new_sigma.min()), float(new_sigma.max()),
        )
        return sigma_a
