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
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pysuto.acc import RuleSet


@dataclass(frozen=True)
class NodePairTable:
    """Admissible ordered node pairs.

    Parameters
    ----------
    from_id, to_id : numpy.ndarray
        The pairs the sector, entity and region rules admit, ``from_id`` outer.
    n_rule_pairs : int
        The pairs the sector and entity rules admit, before the region rule.

    Attributes
    ----------
    from_id, to_id : numpy.ndarray
        The pairs the sector, entity and region rules admit, ``from_id`` outer.
    n_rule_pairs : int
        The pairs the sector and entity rules admit, before the region rule.
    """

    from_id:      np.ndarray
    to_id:        np.ndarray
    n_rule_pairs: int


def _check_node_index(node_index: pd.DataFrame) -> None:
    """Raise unless the nodes are indexed ``0 … n-1`` and none lacks a label."""
    if not node_index.index.equals(pd.RangeIndex(len(node_index))):
        raise ValueError("node_index must be indexed 0 … n-1: the node ids are "
                         "positions")
    missing = node_index[["sector", "entity", "region"]].isna().any(axis=1)
    if missing.any():
        raise ValueError(
            f"nodes with a missing sector, entity or region: "
            f"{node_index.index[missing].tolist()}")


def _type_codes(node_index: pd.DataFrame):
    """Codes of the unique (sector, entity) types of the nodes, and the type table."""
    codes, types = pd.factorize(
        pd.MultiIndex.from_arrays([node_index["sector"], node_index["entity"]])
    )
    return np.asarray(codes, dtype=np.int64), list(types)


def node_pair_table(ruleset: RuleSet, node_index: pd.DataFrame) -> NodePairTable:
    """Admissible ordered node pairs of ``node_index`` under ``ruleset``.

    Parameters
    ----------
    ruleset : RuleSet
        The admissibility tables.
    node_index : pandas.DataFrame
        The nodes, indexed ``0 … n-1``, with columns ``sector``, ``entity`` and
        ``region``.

    Returns
    -------
    NodePairTable
        The pairs the sector, entity and region rules admit.

    Raises
    ------
    ValueError
        If ``node_index`` is not indexed ``0 … n-1``, or a node has a missing sector,
        entity or region.
    """
    _check_node_index(node_index)
    codes, types = _type_codes(node_index)
    n_types = len(types)
    rule_ok = np.zeros((n_types, n_types), dtype=bool)
    same_region_required = np.zeros((n_types, n_types), dtype=bool)
    for a, (sf, ef) in enumerate(types):          # a, b: the type of the from/to node
        for b, (st, et) in enumerate(types):
            if ruleset.is_sector_pair_admissible(sf, st) and (ef, et) in ruleset.accounting:
                rule_ok[a, b] = True
                same_region_required[a, b] = ruleset.requires_same_region(sf, st, ef, et)

    ok = rule_ok[codes[:, None], codes[None, :]]
    n_rule_pairs = int(ok.sum())
    region = pd.factorize(node_index["region"])[0]
    same_region = region[:, None] == region[None, :]
    ok &= ~same_region_required[codes[:, None], codes[None, :]] | same_region
    from_id, to_id = np.nonzero(ok)
    return NodePairTable(from_id.astype(np.int64), to_id.astype(np.int64), n_rule_pairs)


def edge_index_from_pairs(pairs: NodePairTable, time_range, valuation) -> pd.DataFrame:
    """The edge index: every pair at every time (outer) and valuation (inner).

    Parameters
    ----------
    pairs : NodePairTable
        The admissible node pairs.
    time_range : iterable of str
        The time labels.
    valuation : iterable of str
        The valuation labels.

    Returns
    -------
    pandas.DataFrame
        Columns ``edge_id, from_id, to_id, time, valuation``; ``edge_id`` counts from 0.
    """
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
        # object, not the pandas 3 string dtype: the labels stay Python strings
        "time":      pd.Series(np.tile(np.repeat(times, n_v), len(pairs.from_id)),
                               dtype=object),
        "valuation": pd.Series(np.tile(vals, len(pairs.from_id) * n_t), dtype=object),
    })


def structural_masks(ruleset: RuleSet, edge_index: pd.DataFrame,
                     node_index: pd.DataFrame) -> dict[str, np.ndarray]:
    """The built-in masks, each ``(n_edges,)`` bool and aligned to ``edge_index``.

    The masks are ``supply`` / ``use``: the sector pair is in the supply / use table;
    ``tradable``: the from-sector is a tradable flow; ``sb``: the to-entity is ``"SB"``;
    ``cross_region``: the endpoints' regions differ (the edge scope of bilateral feeds,
    ADR 0014).

    Parameters
    ----------
    ruleset : RuleSet
        The admissibility tables.
    edge_index : pandas.DataFrame
        The edge index, with columns ``from_id`` and ``to_id``.
    node_index : pandas.DataFrame
        The nodes, indexed ``0 … n-1``.

    Returns
    -------
    dict
        ``{mask name: bool array}``, each of shape ``(n_edges,)``.

    Raises
    ------
    ValueError
        If ``node_index`` is not indexed ``0 … n-1``.
    """
    if not node_index.index.equals(pd.RangeIndex(len(node_index))):
        raise ValueError("node_index must be indexed 0 … n-1: the node ids are "
                         "positions")
    sectors = pd.unique(node_index["sector"])
    pos = {s: i for i, s in enumerate(sectors)}
    sector_code = node_index["sector"].map(pos).to_numpy(dtype=np.int64)
    supply_t = np.zeros((len(sectors), len(sectors)), dtype=bool)
    use_t = np.zeros_like(supply_t)
    for i, sector_from in enumerate(sectors):
        for j, sector_to in enumerate(sectors):
            supply_t[i, j] = (sector_from, sector_to) in ruleset.supply_pairs
            use_t[i, j] = (sector_from, sector_to) in ruleset.use_pairs
    tradable_t = np.array([s in ruleset.tradable_flows for s in sectors], dtype=bool)

    from_id = edge_index["from_id"].to_numpy()
    to_id = edge_index["to_id"].to_numpy()
    code_from, code_to = sector_code[from_id], sector_code[to_id]
    region = node_index["region"].to_numpy()
    return {
        "supply":       supply_t[code_from, code_to],
        "use":          use_t[code_from, code_to],
        "tradable":     tradable_t[code_from],
        "sb":           node_index["entity"].to_numpy()[to_id] == "SB",
        "cross_region": region[from_id] != region[to_id],
    }
