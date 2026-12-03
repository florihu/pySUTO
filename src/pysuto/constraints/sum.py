"""
sum.py
======
``SumConstraintBuilder`` — Type-2 soft-sum rows: Σ values across a CSV-defined
edge group equals a per-timestep target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from pysuto.acc import BALANCE_ENTITIES
from pysuto.logging import get_logger
from pysuto.lp import P_DEFAULT
from pysuto.relation.param_relation import ParamRelationResolver, expand_edge_index
from pysuto.relation.params import SELECTOR_KEYS, ParamRow, is_wildcard
from pysuto.relation.relation import Relation

from .activation import SumPrior
from .base import BaseConstraintBuilder, ConstraintBlock
from .emit import emit
from .naming import SENSE_EQ, TYPE_SUM, _safe, build_constraint_id

_log = get_logger(__name__)

# The σ_c rules of a sum row (SumConstraintBuilder docstring).
SIGMA_CK_MODES = ("sd", "pedigree", "fraction_of_flow", "p_mean")


def _sum_row(*, variant, specs, time, valuation, edge_ids, coefficients, c_k, mode,
             sigma_value, sigma_fraction, prior_ids=None, sector=None, region=None,
             entity=None, entity_sub=None):
    """One soft-sum :class:`Relation` and its prior record.

    ``mode`` is the σ_c rule: ``"sd"`` and ``"pedigree"`` take ``sigma_value``; the
    other two read the prior of ``prior_ids`` in each year (``fraction_of_flow``:
    default the row's own edges), so the Relation carries σ = 0 and the record
    ``(mode, ids, fraction)`` the rule needs, else ``None``. An unknown mode, or
    ``"p_mean"`` without ``prior_ids``, raises ``ValueError``.
    """
    label = build_constraint_id(TYPE_SUM, variant, *specs, year=time)
    if mode not in SIGMA_CK_MODES:
        raise ValueError(
            f"SumConstraintBuilder: constraint {label!r} has "
            f"sigma_ck_mode={mode!r}; expected one of {list(SIGMA_CK_MODES)}.")
    if mode == "p_mean" and not len(prior_ids if prior_ids is not None else ()):
        raise ValueError(
            f"SumConstraintBuilder: constraint {label!r} has "
            f"sigma_ck_mode='p_mean' but no right-hand-side edges to propagate σ "
            f"over; its σ_c would stay 0.")
    static = mode in ("sd", "pedigree")
    rel = Relation(
        edges        = np.asarray(edge_ids, dtype=np.int64),
        coefficients = np.asarray(coefficients, dtype=np.float64),
        type         = TYPE_SUM,
        variant      = variant,
        specs        = tuple(specs),
        time         = time,
        valuation    = valuation,
        rhs          = c_k,
        sense        = SENSE_EQ,
        hard         = False,
        sigma        = sigma_value if static else 0.0,
        meta         = {"sector": sector, "region": region, "entity": entity,
                        "entity_sub": entity_sub},
    )
    if static:
        return rel, None
    ids = edge_ids if prior_ids is None else prior_ids
    return rel, _Prior(mode, np.asarray(ids, dtype=np.int64), sigma_fraction)


@dataclass(frozen=True, eq=False)
class _Prior:
    """The prior-dependent σ rule of one sum row: ``mode`` reads the prior over ``edges``
    (``fraction_of_flow``: its supply edges; ``p_mean``: its right-hand side)."""
    mode:     str
    edges:    np.ndarray
    fraction: float


def _node_meta(n_row, ni) -> dict:
    """The ``row_meta`` identity columns of a node-sum row from its node."""
    return {
        "sector":     str(n_row["sector"]),
        "region":     str(n_row["region"]),
        "entity":     str(n_row["entity"]),
        "entity_sub": (str(n_row.get("entity_sub", ""))
                       if "entity_sub" in ni.columns else None),
    }


def _append(rels: list, priors: dict, row) -> None:
    """Add a :func:`_sum_row` result to the rows and the priors of a builder."""
    rel, prior = row
    if prior is not None:
        priors[len(rels)] = prior
    rels.append(rel)


class SumConstraintBuilder(BaseConstraintBuilder):
    """Build soft equality sum constraints: Σ coeff_i · a_i = c_k + ε_k.

    Four construction modes. :meth:`from_mask_anchor` is the one a case builds with
    (every scale total and level anchor, mode ``"sd"``); the other three are
    tests-only API, no case registers them:

    * :meth:`from_mask_anchor` anchors the group-sum of a masked edge family.
    * :meth:`from_acc_struct` auto-derives the "useful supply" balance from topology.
    * :meth:`from_acc_struct_subentity` builds entity/entity_sub-routed sums.
    * :meth:`from_csv` loads user-defined sum constraints from a CSV file (the
      bilateral anchoring rows of ADR 0001).

    The rows are ``Relation`` objects emitted by ``pysuto.constraints.emit.emit``,
    gated by year: a row off its own year is switched off. σ_c is the spec's
    ``sigma_ck_value`` for modes ``"sd"`` and ``"pedigree"`` (pedigree: pre-computed by
    the caller). Mode ``"fraction_of_flow"`` (σ_c = fraction · Σ|f_agg| of the supply
    edges) and mode ``"p_mean"`` (c = Σ f_agg and σ_c the Lp combination of σ_agg over
    the right-hand-side edges) read the prior in each year. An unknown mode, or
    ``"p_mean"`` on a row without right-hand-side edges, raises.

    Parameters
    ----------
    relations : list
        The soft-sum ``Relation`` rows, in row order (``hard=False``,
        ``sense="eq"``).
    priors : dict or None, default None
        ``{row index: prior}`` of the rows whose σ rule reads the prior
        (``fraction_of_flow``, ``p_mean``). ``None`` means no row reads the prior.
    p : float, default ``P_DEFAULT``
        The Lp exponent of ``p_mean``.

    Raises
    ------
    ValueError
        If a prior has a mode other than ``fraction_of_flow`` or ``p_mean``.
    """

    def __init__(self, relations: list[Relation], priors: Optional[dict] = None,
                 p: float = P_DEFAULT):
        self._relations = relations
        self._priors    = priors or {}
        self._p         = p
        for prior in self._priors.values():
            if prior.mode not in ("fraction_of_flow", "p_mean"):
                raise ValueError(
                    f"SumConstraintBuilder: prior rule with sigma_ck_mode={prior.mode!r}; "
                    f"expected 'fraction_of_flow' or 'p_mean'.")

    @staticmethod
    def _resolve_scope_mask(acc_struct, mask_name: Optional[str]) -> np.ndarray:
        if mask_name is None:
            return np.ones(acc_struct.n_edges, dtype=bool)
        if mask_name not in acc_struct.masks:
            raise ValueError(
                f"SumConstraintBuilder(mask={mask_name!r}): mask not in "
                f"acc_struct.masks. Available: {sorted(acc_struct.masks)}"
            )
        return acc_struct.masks[mask_name]

    # ------------------------------------------------------------------
    # Factory: auto-derive from acc_struct topology
    # ------------------------------------------------------------------

    @classmethod
    def from_acc_struct(
        cls,
        acc_struct,
        *,
        sigma_fraction: float,
        entity_filter: Optional[set] = None,
        mask: Optional[str] = None,
    ) -> "SumConstraintBuilder":
        """Build one soft sum constraint per balance node and timestep.

        The constraint is ``Σ useful_supply_i = Σ use_inputs_i`` (excluding SB edges)
        for every (Flow | Process) node.

        Parameters
        ----------
        acc_struct : AccountingStructure
            The structure to read.
        sigma_fraction : float
            ``σ_c = sigma_fraction × (sum of the supply flow magnitudes)``.
        entity_filter : set of str or None, default None
            The entities to include. ``None`` means ``{Flow, Process}``.
        mask : str or None, default None
            If set, only edges in ``acc_struct.masks[mask]`` are considered. Nodes with
            no remaining supply or no remaining use after filtering are skipped.
            ``None`` applies no mask.

        Returns
        -------
        SumConstraintBuilder
            The builder holding the rows.
        """
        if entity_filter is None:
            entity_filter = BALANCE_ENTITIES

        ei       = acc_struct.edge_index
        ni       = acc_struct.node_index
        sf_mask  = acc_struct.masks["supply"]
        uf_mask  = acc_struct.masks["use"]
        sb_mask  = acc_struct.masks["sb"]
        t_arr    = ei["time"].values
        v_arr    = ei["valuation"].values
        times    = acc_struct.time_range
        valuations = list(acc_struct.valuation)
        scope    = cls._resolve_scope_mask(acc_struct, mask)

        rels, priors = [], {}
        for time in times:
            t_mask_base = (t_arr == str(time)) & scope
            for valuation in valuations:
                t_mask = t_mask_base & (v_arr == valuation)

                # Anchor each row on supply edges of this valuation. Splitting
                # by valuation keeps every emitted row unit-coherent.
                supply_to_nodes = set(ei.loc[t_mask & sf_mask & ~sb_mask, "to_id"].values)
                use_from_nodes  = set(ei.loc[t_mask & uf_mask, "from_id"].values)
                balanced = supply_to_nodes & use_from_nodes

                for nid in sorted(balanced):
                    entity = str(ni.loc[nid, "entity"])
                    if entity not in entity_filter:
                        continue

                    sup_ids = ei.loc[
                        t_mask & sf_mask & ~sb_mask & (ei["to_id"].values == nid),
                        "edge_id",
                    ].values.tolist()
                    use_ids = ei.loc[
                        t_mask & uf_mask & (ei["from_id"].values == nid),
                        "edge_id",
                    ].values.tolist()

                    if not sup_ids or not use_ids:
                        continue

                    all_ids   = sup_ids + use_ids
                    all_coeff = [1.0] * len(sup_ids) + [-1.0] * len(use_ids)
                    n_row = ni.loc[nid]

                    sector = str(n_row["sector"])
                    region = str(n_row["region"])
                    _append(rels, priors, _sum_row(
                        variant        = "usefulsupply",
                        specs          = (sector, region, valuation),
                        time           = str(time),
                        valuation      = valuation,
                        edge_ids       = all_ids,
                        coefficients   = all_coeff,
                        c_k            = 0.0,
                        mode           = "fraction_of_flow",
                        sigma_value    = 0.0,
                        sigma_fraction = sigma_fraction,
                        prior_ids      = sup_ids,
                        **_node_meta(n_row, ni),
                    ))

        return cls(rels, priors)

    # ------------------------------------------------------------------
    # Factory: entity/entity_sub-routed sum constraints
    # ------------------------------------------------------------------

    @classmethod
    def from_acc_struct_subentity(
        cls,
        acc_struct,
        entity_filter: set,
        *,
        rhs_in_entity: set = frozenset(),
        rhs_out_entity: set = frozenset(),
        rhs_out_entity_sub: set = frozenset(),
        lhs_neg_out_entity_sub: set = frozenset(),
        sigma_mode: str = "p_mean",
        sigma_fraction: float,
        p: float = P_DEFAULT,
        mask: Optional[str] = None,
    ) -> "SumConstraintBuilder":
        """Build one soft sum constraint per (node, time) pair.

        The nodes are those whose entity is in ``entity_filter``. Each incident edge is
        assigned a role based on the entity / entity_sub of the *other* node.
        Unmatched edges default to LHS +1.

        Parameters
        ----------
        acc_struct : AccountingStructure
            The structure to read.
        entity_filter : set of str
            The entities of the nodes that get a row.
        rhs_in_entity : set of str, default ``frozenset()``
            Incoming edges whose other node has one of these entities go to the RHS.
        rhs_out_entity : set of str, default ``frozenset()``
            Outgoing edges whose other node has one of these entities go to the RHS.
        rhs_out_entity_sub : set of str, default ``frozenset()``
            Outgoing edges whose other node has one of these entity_sub values go to the
            RHS.
        lhs_neg_out_entity_sub : set of str, default ``frozenset()``
            Outgoing edges whose other node has one of these entity_sub values go to the
            LHS with coefficient −1.
        sigma_mode : str, default "p_mean"
            ``"p_mean"`` (Lp / power-mean propagation of ``sigma_agg`` over the RHS
            edges, ``_rhs_ids``, with exponent ``p``) or
            ``"fraction_of_flow"``.
        sigma_fraction : float
            Used only when ``sigma_mode="fraction_of_flow"``.
        p : float, default ``P_DEFAULT``
            The Lp exponent of ``p_mean``.
        mask : str or None, default None
            If set, only edges in ``acc_struct.masks[mask]`` are considered. ``None``
            applies no mask.

        Returns
        -------
        SumConstraintBuilder
            The builder holding the rows.
        """
        ei    = acc_struct.edge_index
        ni    = acc_struct.node_index
        t_arr = ei["time"].values
        v_arr = ei["valuation"].values
        times = acc_struct.time_range
        valuations = list(acc_struct.valuation)
        scope = cls._resolve_scope_mask(acc_struct, mask)

        # Pre-build lookup arrays for the other-node's entity and entity_sub
        from_entity     = ni.loc[ei["from_id"].values, "entity"].values
        to_entity       = ni.loc[ei["to_id"].values,   "entity"].values
        to_entity_sub   = ni.loc[ei["to_id"].values,   "entity_sub"].values
        eids            = ei["edge_id"].values
        from_ids        = ei["from_id"].values
        to_ids          = ei["to_id"].values

        rels, priors = [], {}
        for time in times:
            t_mask_base = (t_arr == str(time)) & scope
            for valuation in valuations:
                t_mask = t_mask_base & (v_arr == valuation)

                # Nodes of the right entity type that appear at (time, valuation)
                node_ids = sorted(set(
                    ni.index[ni["entity"].isin(entity_filter)].tolist()
                ) & (
                    set(from_ids[t_mask]) | set(to_ids[t_mask])
                ))

                for nid in node_ids:
                    lhs_pos, lhs_neg, rhs_ids = [], [], []

                    in_mask = t_mask & (to_ids == nid)
                    for eid, other_entity in zip(eids[in_mask], from_entity[in_mask]):
                        if other_entity in rhs_in_entity:
                            rhs_ids.append(eid)
                        else:
                            lhs_pos.append(eid)

                    out_mask = t_mask & (from_ids == nid)
                    for eid, other_entity, other_sub in zip(
                        eids[out_mask], to_entity[out_mask], to_entity_sub[out_mask]
                    ):
                        other_sub_str = str(other_sub) if other_sub is not None and str(other_sub) != "nan" else None
                        if other_entity in rhs_out_entity or other_sub_str in rhs_out_entity_sub:
                            rhs_ids.append(eid)
                        elif other_sub_str in lhs_neg_out_entity_sub:
                            lhs_neg.append(eid)
                        else:
                            lhs_pos.append(eid)

                    lhs_edges = lhs_pos + lhs_neg
                    if not lhs_edges or not rhs_ids:
                        continue

                    all_ids   = lhs_pos + lhs_neg
                    all_coeff = [1.0] * len(lhs_pos) + [-1.0] * len(lhs_neg)
                    n_row = ni.loc[nid]

                    sector = str(n_row["sector"])
                    region = str(n_row["region"])
                    _append(rels, priors, _sum_row(
                        variant        = "subentity",
                        specs          = (sector, region, valuation),
                        time           = str(time),
                        valuation      = valuation,
                        edge_ids       = all_ids,
                        coefficients   = all_coeff,
                        c_k            = 0.0,
                        mode           = sigma_mode,
                        sigma_value    = 0.0,
                        sigma_fraction = sigma_fraction,
                        prior_ids      = rhs_ids,
                        **_node_meta(n_row, ni),
                    ))

        _log.info(
            "SumConstraintBuilder.from_acc_struct_subentity: %d rows (entity_filter=%s)",
            len(rels), sorted(entity_filter),
        )
        return cls(rels, priors, p=p)

    # ------------------------------------------------------------------
    # Factory: load from CSV
    # ------------------------------------------------------------------

    @classmethod
    def from_csv(
        cls,
        path: str,
        acc_struct,
        mask: Optional[str] = None,
    ) -> "SumConstraintBuilder":
        """Load user-defined sum constraints from a long-format CSV.

        Resolved edges that fall outside ``mask`` are dropped from each spec. A
        constraint whose remaining edges are empty is skipped with a warning.

        The ``constraint_id`` column becomes the grammar ``variant`` slot and
        must be **underscore-free** (``_`` is the id slot separator); a label
        containing ``_`` raises ``ConstraintIdError``.

        Required columns are ``constraint_id``, ``coefficient`` and ``c_k`` (a blank
        ``c_k`` raises). Optional columns are ``description``, ``sigma_ck_mode``
        (default ``"sd"``; ``"sd"``, ``"pedigree"`` and ``"fraction_of_flow"`` are
        priced here, an unknown mode or ``"p_mean"`` raises), ``sigma_ck_value`` and
        ``sigma_ck_fraction``. The edge selector columns, all with the ``*`` wildcard,
        are ``sector_from``, ``entity_from``, ``region_from``, ``sector_to``,
        ``entity_to``, ``region_to``, ``time`` and ``valuation``.

        Parameters
        ----------
        path : str
            The CSV file.
        acc_struct : AccountingStructure
            The structure the selectors are resolved against.
        mask : str or None, default None
            The name of a mask in ``acc_struct.masks``. ``None`` applies no mask.

        Returns
        -------
        SumConstraintBuilder
            The builder holding the rows.
        """
        _NUMERIC_COLS = {"c_k", "coefficient", "sigma_ck_value", "sigma_ck_fraction"}

        def _read_cell(val, default):
            s = str(val).strip()
            return default if is_wildcard(s) else float(s)

        df = pd.read_csv(path, dtype=str, keep_default_na=False,
                         na_values=[""]).fillna("*")
        resolver = ParamRelationResolver(acc_struct)
        scope = cls._resolve_scope_mask(acc_struct, mask)

        # Map CSV selector columns to the 8 A-field keys the resolver expects.
        _col_map = {
            "sector_from": "a_sector_from", "entity_from": "a_entity_from",
            "region_from": "a_region_from", "sector_to":   "a_sector_to",
            "entity_to":   "a_entity_to",   "region_to":   "a_region_to",
            "time":        "a_time",         "valuation":   "a_valuation",
        }

        edge_val = acc_struct.edge_index["valuation"].values

        grouped = df.groupby("constraint_id", sort=False)
        rels, priors = [], {}

        for cid, grp in grouped:
            all_ids, all_coeff = [], []
            c_k  = _read_cell(grp["c_k"].iloc[0], None)
            if c_k is None:
                raise ValueError(
                    f"SumConstraintBuilder.from_csv: constraint {cid!r} has a blank c_k.")
            mode = str(grp.get("sigma_ck_mode", pd.Series(["sd"])).iloc[0]).strip()
            sv   = _read_cell(grp.get("sigma_ck_value",    pd.Series(["0"])).iloc[0], 0.0)
            sf   = _read_cell(grp.get("sigma_ck_fraction", pd.Series(["0"])).iloc[0], 0.0)

            for _, row in grp.iterrows():
                # Build a pseudo-row with "a_*" keys for the resolver.
                a_row = ParamRow(selectors={
                    **dict.fromkeys(SELECTOR_KEYS, "*"),
                    **{dst: str(row.get(src, "*")).strip()
                       for src, dst in _col_map.items()},
                })
                coeff = float(row["coefficient"])

                for eid in resolver.match_a_edges(a_row):
                    if not scope[eid]:
                        continue
                    all_ids.append(eid)
                    all_coeff.append(coeff)

            if not all_ids:
                _log.warning("SumConstraintBuilder: constraint '%s' matched no edges", cid)
                continue

            # Resolve spec time: if every CSV row in the group names the same
            # single year (no wildcards), the constraint is year-locked to
            # that year. Otherwise (mixed years, or any wildcard) it gets
            # time=None; the engine's per-year partition rejects such a row
            # because it would couple years (#51).
            time_vals = (
                grp["time"].astype(str).str.strip().unique().tolist()
                if "time" in grp.columns else []
            )
            if len(time_vals) == 1 and not is_wildcard(time_vals[0]):
                spec_time = time_vals[0]
            else:
                spec_time = None

            # Per-valuation split: if a CSV constraint resolves to edges
            # spanning multiple valuations, emit one sub-spec per valuation.
            # Keeps every row in G unit-coherent (hard rule: no Mass+CC mixing).
            ids_arr   = np.asarray(all_ids, dtype=np.int64)
            coeff_arr = np.asarray(all_coeff, dtype=float)
            row_vals  = edge_val[ids_arr]
            unique_vals = sorted(set(row_vals.tolist()))

            if len(unique_vals) > 1:
                _log.warning(
                    "SumConstraintBuilder: constraint '%s' resolves to %d valuations %s — "
                    "auto-splitting into one row per valuation",
                    cid, len(unique_vals), unique_vals,
                )

            # The user-supplied constraint_id becomes the grammar `variant` slot
            # — it must be underscore-free (the slot separator). _safe raises a
            # ConstraintIdError pointing at the offending csv label otherwise.
            variant = _safe(cid, field="csv constraint_id")
            for val in unique_vals:
                mask_v = (row_vals == val)
                sub_ids   = ids_arr[mask_v].tolist()
                sub_coeff = coeff_arr[mask_v].tolist()
                _append(rels, priors, _sum_row(
                    variant        = variant,
                    specs          = (val,),
                    time           = spec_time,
                    valuation      = val,
                    edge_ids       = sub_ids,
                    coefficients   = sub_coeff,
                    c_k            = c_k,
                    mode           = mode,
                    sigma_value    = sv,
                    sigma_fraction = sf,
                    # a CSV row names no right-hand side: only fraction_of_flow reads
                    # the prior, over its supply (positive-coefficient) edges
                    prior_ids      = ([e for e, c in zip(sub_ids, sub_coeff) if c > 0]
                                      if mode == "fraction_of_flow" else None),
                ))

        return cls(rels, priors)

    # ------------------------------------------------------------------
    # Factory: anchor the group-sum of a masked edge family to a reference
    # ------------------------------------------------------------------

    @classmethod
    def from_mask_anchor(
        cls,
        acc_struct,
        mask,
        anchor_values: np.ndarray,
        group_keys: tuple = ("region_to", "time", "valuation"),
        *,
        sigma_cv: float,
        coeff: float = 1.0,
        id_prefix: str = "anchor",
        min_abs_c: float = 1e-9,
        sigma_cv_resolver=None,
        p: float = P_DEFAULT,
    ) -> "SumConstraintBuilder":
        """Build one soft-sum anchor row per group of masked edges.

        For every group (unique combination of ``group_keys`` over the masked
        edges) the row pins ``Σ coeff·a_e = c`` where the target
        ``c = Σ anchor_values[e]`` over the group's edges, with a tight
        relative ``σ_c = sigma_cv·|c|`` (mode "sd", static).

        Fully general: ``mask`` selects the edge family, ``group_keys`` choose
        how rows are bucketed, and ``anchor_values`` is any per-edge reference
        vector (e.g. a feed's ``F_root``) whose group-sum is the genuine
        target. Grouping by a dimension is equivalent to *summing over* every
        other dimension, so re-aggregating a disaggregated feed is just
        choosing the right ``group_keys``.

        Parameters
        ----------
        acc_struct : AccountingStructure
            The structure to read.
        mask : str or numpy.ndarray
            The name of a mask in ``acc_struct.masks`` or a bool array of shape
            ``(n_edges,)``.
        anchor_values : numpy.ndarray
            Shape ``(n_edges,)``, the reference values; the per-group target is their
            nan-safe sum over the group's masked edges (a NaN entry reads as 0; the
            engine rejects a NaN ``f_agg`` only after the builders exist).
        group_keys : tuple of str, default ``("region_to", "time", "valuation")``
            The columns of the expanded edge index to group by. Keep ``time`` and
            ``valuation`` in here to leave rows year-locked (per-year deactivation) and
            unit-coherent.
        sigma_cv : float
            ``σ_c = sigma_cv · |c|``.
        coeff : float, default 1.0
            The LHS coefficient applied to every edge in a group.
        id_prefix : str, default "anchor"
            The variant slot of the constraint ids.
        min_abs_c : float, default 1e-9
            Groups with ``|c| ≤ min_abs_c`` are skipped (no anchor data, such as the
            valuations the reference does not cover).
        sigma_cv_resolver : callable or None, default None
            ``(key_map, edge_ids) -> float`` returning the cv for one group (``key_map``
            maps each group key to its value, ``edge_ids`` are the group's edges).
            Overrides ``sigma_cv`` per group; it returns ``None`` to keep the ``sigma_cv``
            fallback. ``None`` for the argument uses ``sigma_cv`` for every group.
        p : float, default ``P_DEFAULT``
            The builder's Lp exponent.

        Returns
        -------
        SumConstraintBuilder
            The builder holding the anchor rows.

        Raises
        ------
        ValueError
            If a mask array does not have shape ``(n_edges,)``.
        """
        if isinstance(mask, str):
            scope = cls._resolve_scope_mask(acc_struct, mask)
            mask_label = mask
        else:
            scope = np.asarray(mask, dtype=bool)
            if scope.shape != (acc_struct.n_edges,):
                raise ValueError(
                    f"from_mask_anchor: mask array shape {scope.shape} != "
                    f"({acc_struct.n_edges},)"
                )
            mask_label = "<array>"

        ei_exp = expand_edge_index(acc_struct.edge_index, acc_struct.node_index)
        anchor = np.asarray(anchor_values, dtype=float)

        masked = ei_exp[scope].copy()
        masked["_anchor"] = anchor[scope]

        rels = []
        for key_vals, grp in masked.groupby(list(group_keys), sort=True):
            c = float(np.nansum(grp["_anchor"].values))
            if abs(c) <= min_abs_c:
                continue
            key_tuple = key_vals if isinstance(key_vals, tuple) else (key_vals,)
            key_map = dict(zip(group_keys, key_tuple))
            edge_ids = grp["edge_id"].astype(int).tolist()
            cv = sigma_cv
            if sigma_cv_resolver is not None:
                resolved = sigma_cv_resolver(key_map, edge_ids)
                if resolved is not None:
                    cv = float(resolved)
            # `time` (if grouped on) lands in the year slot; every other group
            # key becomes a spec token. id_prefix is the grammar `variant`.
            variant = _safe(id_prefix, field="anchor id_prefix")
            spec_tokens = [str(key_map[k]) for k in group_keys if k != "time"]
            rels.append(_sum_row(
                variant        = variant,
                specs          = spec_tokens,
                time           = str(key_map["time"]) if "time" in key_map else None,
                valuation      = (str(key_map["valuation"])
                                  if "valuation" in key_map else None),
                edge_ids       = edge_ids,
                coefficients   = [coeff] * len(edge_ids),
                c_k            = c,
                mode           = "sd",
                sigma_value    = cv * abs(c),
                sigma_fraction = 0.0,
                # Node-sum rows (grouped on a sector key) carry their node identity in
                # sector/region, symmetric fills; set-sum rows (no sector key) leave
                # sector None.
                sector         = (str(key_map.get("sector_from", key_map.get("sector_to")))
                                  if ("sector_from" in key_map or "sector_to" in key_map)
                                  else None),
                region         = (str(key_map.get("region_to", key_map.get("region_from")))
                                  if ("region_to" in key_map or "region_from" in key_map)
                                  else None),
            )[0])

        _log.info(
            "SumConstraintBuilder.from_mask_anchor: %d anchor rows "
            "(mask=%s, %d edges in scope, group_keys=%s, cv=%.3g)",
            len(rels), mask_label, int(scope.sum()), list(group_keys), sigma_cv,
        )
        return cls(rels, p=p)

    # ------------------------------------------------------------------

    def build(self, acc_struct) -> ConstraintBlock:
        """Build the rows of the builder.

        Parameters
        ----------
        acc_struct : AccountingStructure
            The structure the rows are built for.

        Returns
        -------
        ConstraintBlock
            The rows of the builder.
        """
        rules = ()
        if self._priors:
            rows = sorted(self._priors)
            rules = (SumPrior(
                rows      = np.asarray(rows, dtype=np.int64),
                modes     = tuple(self._priors[r].mode for r in rows),
                fractions = tuple(self._priors[r].fraction for r in rows),
                edges     = tuple(self._priors[r].edges for r in rows),
                p         = self._p,
            ),)
        block = emit(self._relations, acc_struct.n_edges, gated=True, keep_untimed=True,
                     rules=rules)
        if self._relations:
            _log.info("SumConstraintBuilder.build: %d rows", len(self._relations))
        return block
