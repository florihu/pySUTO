"""admissibility.py
====================
The admissible edge space of an accounting structure, computed once as a vectorised
node-pair table.

An edge ``(from_id, to_id, time, valuation)`` is admissible when the sector pair is in
the supply or the use table, the entity pair is in the accounting table, and, where the
:class:`~pysuto.acc.RuleSet` requires the same region, both endpoints share it. The
rules stay in the ``RuleSet``; this module only evaluates them over all node pairs:

  * :func:`node_pair_table` — the admissible ordered node pairs, in row-major order
    (``from_id`` outer, ``to_id`` inner). The edge order, and so every array index
    downstream, follows from it.
  * :func:`edge_index_from_pairs` — the pairs repeated over time (outer) and valuation
    (inner).
  * :func:`structural_masks` — the built-in masks of an edge index; one function serves
    the build and the load of a structure.

``RuleSet.requires_same_region`` is called once per pair of unique (sector, entity)
types, never per node pair or per edge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class NodePairTable:
    """Admissible ordered node pairs.

    Attributes
    ----------
    from_id, to_id : int64 arrays
        The pairs the sector, entity and region rules admit, ``from_id`` outer.
    n_rule_pairs : int
        The pairs the sector and entity rules admit, before the region rule.
    """

    from_id:      np.ndarray
    to_id:        np.ndarray
    n_rule_pairs: int


def _type_codes(node_index: pd.DataFrame):
    """Codes of the unique (sector, entity) types of the nodes, and the type table."""
    codes, types = pd.factorize(
        pd.MultiIndex.from_arrays([node_index["sector"], node_index["entity"]])
    )
    return np.asarray(codes, dtype=np.int64), list(types)


def node_pair_table(ruleset, node_index: pd.DataFrame) -> NodePairTable:
    """Admissible ordered node pairs of ``node_index`` (positions ``0 … n-1``) under
    ``ruleset``."""
    codes, types = _type_codes(node_index)
    k = len(types)
    rule_ok = np.zeros((k, k), dtype=bool)
    same_req = np.zeros((k, k), dtype=bool)
    for a, (sf, ef) in enumerate(types):
        for b, (st, et) in enumerate(types):
            if ruleset.is_sector_pair_admissible(sf, st) and (ef, et) in ruleset.accounting:
                rule_ok[a, b] = True
                same_req[a, b] = ruleset.requires_same_region(sf, st, ef, et)

    ok = rule_ok[codes[:, None], codes[None, :]]
    n_rule_pairs = int(ok.sum())
    region = pd.factorize(node_index["region"])[0]
    ok &= ~same_req[codes[:, None], codes[None, :]] | (region[:, None] == region[None, :])
    from_id, to_id = np.nonzero(ok)
    return NodePairTable(from_id.astype(np.int64), to_id.astype(np.int64), n_rule_pairs)


def edge_index_from_pairs(pairs: NodePairTable, time_range, valuation) -> pd.DataFrame:
    """The edge index: every pair at every time (outer) and valuation (inner).

    Columns ``edge_id, from_id, to_id, time, valuation``; ``edge_id`` counts from 0."""
    n_t, n_v = len(time_range), len(valuation)
    per_pair = n_t * n_v
    n_edges = len(pairs.from_id) * per_pair
    times = np.empty(n_t, dtype=object)
    times[:] = list(time_range)
    vals = np.empty(n_v, dtype=object)
    vals[:] = list(valuation)
    return pd.DataFrame({
        "edge_id":   np.arange(n_edges, dtype=np.int64),
        "from_id":   np.repeat(pairs.from_id, per_pair),
        "to_id":     np.repeat(pairs.to_id, per_pair),
        "time":      np.tile(np.repeat(times, n_v), len(pairs.from_id)),
        "valuation": np.tile(vals, len(pairs.from_id) * n_t),
    })


def structural_masks(ruleset, edge_index: pd.DataFrame,
                     node_index: pd.DataFrame) -> dict[str, np.ndarray]:
    """The built-in masks, each ``(n_edges,)`` bool and aligned to ``edge_index``.

    ``supply`` / ``use``: the sector pair is in the supply / use table; ``tradable``:
    the from-sector is a tradable flow; ``sb``: the to-entity is ``"SB"``;
    ``cross_region``: the endpoints' regions differ (the edge scope of bilateral feeds,
    ADR 0014)."""
    sectors = pd.unique(node_index["sector"])
    pos = {s: i for i, s in enumerate(sectors)}
    code = node_index["sector"].map(pos).to_numpy(dtype=np.int64)
    supply_t = np.zeros((len(sectors), len(sectors)), dtype=bool)
    use_t = np.zeros_like(supply_t)
    for a, sf in enumerate(sectors):
        for b, st in enumerate(sectors):
            supply_t[a, b] = (sf, st) in ruleset.supply_pairs
            use_t[a, b] = (sf, st) in ruleset.use_pairs
    tradable_t = np.array([s in ruleset.tradable_flows for s in sectors], dtype=bool)

    f = edge_index["from_id"].to_numpy()
    t = edge_index["to_id"].to_numpy()
    cf, ct = code[f], code[t]
    ni = node_index["region"].to_numpy()
    return {
        "supply":       supply_t[cf, ct],
        "use":          use_t[cf, ct],
        "tradable":     tradable_t[cf],
        "sb":           node_index["entity"].to_numpy()[t] == "SB",
        "cross_region": ni[f] != ni[t],
    }
