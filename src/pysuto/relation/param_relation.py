"""
param_relation.py
=================
CSV-driven A→B parametric edge-relation resolver.

Owns the A/B enumeration over the edge catalog (:mod:`pysuto.relation.edge_catalog`).
The params-template column schema (A/B selector fields, wildcards, "same" directive)
and the typed rows live in :mod:`pysuto.relation.params`.

Consumed as a shared seam by Stage 2 (`ParamSource.from_params`)
and Stage 3 (`RatioConstraintBuilder.from_csv`,
`RatioBoundBuilder.from_csv`). Each adapter reads its rows with
`read_params` and calls `ParamRelationResolver.resolve_row(row)`; the resolver
yields a `ResolvedRelation` per matched `(a_edge_id, b_edge_id)` pair without
deriving σ, deduping, or applying any skip policy. Adapters apply
their own row-projection and policy.

Public API
----------
A_PRODUCT_THRESHOLD                         Enumeration-strategy switch
expand_edge_index(edge_index, node_index)   Decode sector/entity/region (defined in
                                            :mod:`pysuto.relation.edge_catalog`)
conc_nominal_lookup(*paths, gross)          (sector, region) → conc nominal
conc_sectors(lookup)                        Sectors a lookup covers
conc_for(lookup, sectors, regions)          Vectorised lookup, region-wildcard fallback
ResolvedRelation                            Resolver output dataclass
ParamRelationResolver(acc_struct)           Resolver entry point
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from pysuto.logging import get_logger

from .edge_catalog import EdgeKey, edge_catalog
# scripts/copper.py and scripts/copper_feed.py import expand_edge_index from here.
from .edge_catalog import expand_edge_index  # noqa: F401
from .params import A_FIELDS, B_FIELDS, ParamRow, is_wildcard, read_params

logger = get_logger(__name__)


# Above which estimated A-product size to switch from enumerate-with-dict-lookup
# to a numpy bitwise-mask strategy (faster for very wildcard-heavy selectors).
A_PRODUCT_THRESHOLD = 100_000


# ---------------------------------------------------------------------------
# Schema-level helpers (public)
# ---------------------------------------------------------------------------

# The param_type of a concentration (content / gross mass) file: conc and ore_grade.
CONC_ACCEPTS = frozenset({"concentration"})


def conc_nominal_lookup(*paths, gross: str) -> dict:
    """Read the ``(sector, region) -> concentration nominal`` lookup of params CSVs.

    Reads the **supply** rows — those pinning a concrete ``a_sector_from`` on the
    gross-mass side (``a_valuation == gross``, the label the acc binds to the
    ``gross`` role: ``acc.valuation_roles.gross``) — and keys each by its
    ``a_region_from``, or ``"*"`` for a region-wildcarded row, which then serves as
    that sector's fallback.

    The key is the region the commodity came *from*, because a traded
    commodity's concentration is a property of what the exporter produced, not
    of where it lands: every leg leaving a region's Flow node carries that
    region's own value. When every row is region-wildcarded, the lookup
    resolves to one value per sector and the region axis is inert; it exists so
    that a region-resolved family can be added without a caller silently
    collapsing it (a dict keyed on sector alone would keep one arbitrary row).

    Later paths win over earlier ones for the same key, so a derived
    region-resolved family can be layered over the hand-maintained defaults.

    Parameters
    ----------
    *paths : str or pathlib.Path or None
        Params CSVs of the concentration family; a ``None`` is skipped.
    gross : str
        The valuation label that the accounting structure binds to the ``gross``
        role.

    Returns
    -------
    dict
        ``{(sector, region): nominal}``; ``region`` is ``"*"`` for a wildcarded row.
    """
    out: dict = {}
    for path in paths:
        if path is None:
            continue
        for row in read_params(path, CONC_ACCEPTS):
            sector = row.selectors["a_sector_from"]
            if is_wildcard(sector) or row.selectors["a_valuation"] != gross:
                continue
            region = row.selectors["a_region_from"]
            if is_wildcard(region):
                region = "*"
            out[(sector, region)] = row.require_nominal()
    return out


def conc_sectors(lookup: dict) -> set:
    """The sectors a :func:`conc_nominal_lookup` result covers."""
    return {s for s, _ in lookup}


def conc_for(lookup: dict, sectors, regions) -> np.ndarray:
    """Vectorised ``(sector, region) -> conc``, falling back to the region wildcard.

    Returns NaN where the sector is absent entirely — the same behaviour a
    sector-keyed ``Series.map`` gave, so untraded sectors still propagate NaN
    rather than silently reading as zero.
    """
    sectors = np.asarray(sectors, dtype=object)
    regions = np.asarray(regions, dtype=object)
    if not lookup:
        return np.full(len(sectors), np.nan)
    s = pd.Series(lookup, dtype=float)
    exact = s.reindex(pd.MultiIndex.from_arrays([sectors, regions])).to_numpy()
    star = s.reindex(
        pd.MultiIndex.from_arrays([sectors, np.full(len(sectors), "*", dtype=object)])
    ).to_numpy()
    return np.where(np.isnan(exact), star, exact)


def conc_twin_map(path, resolver, into: dict | None = None) -> dict:
    """Resolve a concentration CSV (A=Mass, B=CC) into ``CC -> (Mass_edge, conc, σ)``.

    The twin-map builder of ``NetworkImputer`` (CC→Mass twin emission); the trade fill
    reads the same twins through ``ParamSource.from_params(..., twin=True)``. Keyed by
    the CC (B-side) edge, keeping the most specific row per edge; rows with a
    non-positive nominal are dropped.

    Parameters
    ----------
    path : str or pathlib.Path
        A params CSV of the concentration family.
    resolver : ParamRelationResolver
        The resolver of the accounting structure.
    into : dict or None, default None
        An existing map to overlay onto: a later call's rows overwrite earlier ones for
        shared CC edges. ``None`` starts a fresh map.

    Returns
    -------
    dict
        ``{cc_edge_id: (mass_edge_id, conc, sigma)}``; ``into`` itself when given.
    """
    into = {} if into is None else into
    best: dict[int, tuple] = {}  # cc_edge -> (mass_edge, conc, σ, specificity)
    for row in read_params(path, CONC_ACCEPTS):
        nominal = row.require_nominal()
        sig = row.sigma()
        for rr in resolver.resolve_row(row):
            cc = rr.b_edge_id
            if cc not in best or rr.specificity > best[cc][3]:
                best[cc] = (rr.a_edge_id, nominal, sig, rr.specificity)
    for cc, (mass, conc, sig, _) in best.items():
        if conc > 0.0:
            into[cc] = (mass, conc, sig)
    return into


# ---------------------------------------------------------------------------
# Edge-index expansion + per-acc_struct cache
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# A/B enumeration
# ---------------------------------------------------------------------------

def _enumerate_a_edges(row: ParamRow, field_vals):
    """
    Yield all EdgeKeys that match the A-selector of a CSV row.
    Fixed fields → single value; wildcard → all unique values; same → copy counterpart.
    itertools.product runs only over non-same dimensions.
    """
    dims: list = []
    same_to: dict = {}
    for i, (col_key, ei_col, counterpart) in enumerate(A_FIELDS):
        v = row.selectors[col_key]
        if is_wildcard(v):
            dims.append(field_vals(ei_col))
        elif v == "same" and counterpart is not None:
            cpart_pos = next(j for j, (_, ec, _) in enumerate(A_FIELDS) if ec == counterpart)
            same_to[i] = cpart_pos
            dims.append(None)
        else:
            dims.append((v,))
    free_pos  = [i for i in range(8) if dims[i] is not None]
    free_dims = [dims[i] for i in free_pos]
    for combo in itertools.product(*free_dims):
        t: list = [None] * 8
        for idx, pos in enumerate(free_pos):
            t[pos] = combo[idx]
        for pos, cp in same_to.items():
            t[pos] = t[cp]
        if None not in t:
            yield EdgeKey(*t)


def _resolve_b_ids(row: ParamRow, a_key: EdgeKey, cat) -> list:
    """
    Enumerate all B-keys matching the B-selector given a resolved A-edge key,
    and return the corresponding edge_ids via O(1) dict lookup.
    """
    dims: list = []
    for col_key, ei_col, a_col in B_FIELDS:
        v = row.selectors[col_key]
        if is_wildcard(v):
            dims.append(cat.field_values(ei_col))
        elif v == "same":
            dims.append((getattr(a_key, a_col),))
        else:
            dims.append((v,))
    result = []
    for combo in itertools.product(*dims):
        eid = cat.edge_id(combo)
        if eid is not None:
            result.append(eid)
    return result


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResolvedRelation:
    """One (a_edge, b_edge) match produced by ParamRelationResolver.

    Parameters
    ----------
    a_edge_id : int
        Edge id matched by the row's A-selector.
    b_edge_id : int
        Edge id matched by the row's B-selector under that A.
    specificity : int
        Count of non-wildcard A-fields on the originating row; constant across all
        yields from a single row.
    row : ParamRow
        The originating row. Adapters project to their own record format from here.
    """
    a_edge_id:   int
    b_edge_id:   int
    specificity: int
    row:         ParamRow


class ParamRelationResolver:
    """
    Resolves a params-CSV row against an accounting structure's edge index.

    For each input row, yields one ResolvedRelation per (a_edge, b_edge)
    match. Does not derive σ. Does not dedup by specificity. Does not
    apply any skip-on-error policy. Adapters apply their own
    row-projection and policy.

    For consumers that only need the A-side (e.g. SumConstraintBuilder,
    which sums coefficients over an A-matched edge set without any
    paired B edge), call `match_a_edges(row)` directly.

    Parameters
    ----------
    acc_struct : AccountingStructure
        The structure whose edge index the rows are resolved against.
    """

    def __init__(self, acc_struct) -> None:
        self._cat = edge_catalog(acc_struct)

    def _match_a(self, row: ParamRow) -> list:
        """Return [(a_edge_id, a_key), …] for the row's A-selector."""
        cat = self._cat
        n = len(cat.frame)

        # Estimate product size to choose enumeration strategy.
        prod_size = 1
        for col_key, ei_col, _ in A_FIELDS:
            v = row.selectors[col_key]
            if is_wildcard(v) or v == "same":
                prod_size *= len(cat.field_values(ei_col))
                if prod_size > A_PRODUCT_THRESHOLD:
                    break

        if prod_size <= A_PRODUCT_THRESHOLD:
            return [
                (a_id, a_key)
                for a_key in _enumerate_a_edges(row, cat.field_values)
                if (a_id := cat.edge_id(a_key)) is not None
            ]

        a_mask_np = np.ones(n, dtype=bool)
        for col_key, ei_col, counterpart in A_FIELDS:
            val = row.selectors[col_key]
            if is_wildcard(val):
                continue
            if val == "same" and counterpart is not None:
                m = cat.same_mask(ei_col, counterpart)
            else:
                m = cat.value_mask(ei_col, val)
            if m is None:
                a_mask_np = np.zeros(n, dtype=bool)
                break
            a_mask_np &= m
        return [
            (int(aid), cat.key_of(aid))
            for aid in cat.edge_ids[a_mask_np]
        ]

    def match_a_edges(self, row: ParamRow) -> list[int]:
        """Return the A edge ids that match a row's A-selector.

        Used by adapters that only need A-side matching (no paired B edge),
        e.g. SumConstraintBuilder summing coefficients over a matched set.

        Parameters
        ----------
        row : ParamRow
            The params row to match.

        Returns
        -------
        list of int
            The edge ids matched by the A-selector.
        """
        return [aid for aid, _ in self._match_a(row)]

    def resolve_row(self, row: ParamRow) -> Iterator[ResolvedRelation]:
        """Resolve a params row into its matched edge pairs.

        Parameters
        ----------
        row : ParamRow
            The params row to resolve.

        Yields
        ------
        ResolvedRelation
            One per matched ``(a_edge_id, b_edge_id)`` pair.
        """
        spec = row.specificity
        for a_id, a_key in self._match_a(row):
            for b_id in _resolve_b_ids(row, a_key, self._cat):
                yield ResolvedRelation(
                    a_edge_id   = int(a_id),
                    b_edge_id   = int(b_id),
                    specificity = spec,
                    row         = row,
                )
