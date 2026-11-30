"""
edge_catalog.py
===============
The typed edge catalog of an accounting structure: every edge by name (:class:`EdgeKey`),
the series of edges over time, and the one cache of both, owned by the acc object.

The imputers, the params resolver and the ratio relation read edges through it, so the
edge index is decoded once per acc and the grouping of edges into series is one
vectorised routine (:meth:`EdgeCatalog.series`, :meth:`EdgeCatalog.group`).

Public API
----------
expand_edge_index(edge_index, node_index)   Edge index with decoded sector/entity/region
EdgeKey                                     The eight fields that name an edge
EdgeSeries                                  The edges of one key, ordered by time
EdgeCatalog(edge_index, node_index)         The catalog of one accounting structure
edge_catalog(acc)                           The acc's catalog, built on first use
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np
import pandas as pd

# The default series key: one (from, to, valuation) flow over the periods.
SERIES_KEY = ("from_id", "to_id", "valuation")


def expand_edge_index(edge_index: pd.DataFrame, node_index: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of edge_index with decoded sector/entity/region columns added."""
    ei = edge_index.copy().reset_index(drop=True)
    from_vals = node_index.loc[ei["from_id"].values]
    to_vals   = node_index.loc[ei["to_id"].values]
    ei["sector_from"] = from_vals["sector"].values
    ei["entity_from"] = from_vals["entity"].values
    ei["region_from"] = from_vals["region"].values
    ei["sector_to"]   = to_vals["sector"].values
    ei["entity_to"]   = to_vals["entity"].values
    ei["region_to"]   = to_vals["region"].values
    return ei


class EdgeKey(NamedTuple):
    """The eight fields that name an edge, in the column order of ``A_FIELDS``."""
    sector_from: str
    entity_from: str
    region_from: str
    sector_to:   str
    entity_to:   str
    region_to:   str
    time:        str
    valuation:   str


_KEY_COLS = list(EdgeKey._fields)


@dataclass(frozen=True)
class EdgeSeries:
    """The edges of one series key, ordered by time.

    by        The columns that name the series.
    key       The values of the ``by`` columns (read one by name with :meth:`value`).
    edge_ids  Edge ids, int64, ordered by ``ranks`` (ties keep the input order).
    ranks     Global time rank of each edge (position in :attr:`EdgeCatalog.times`).
    times     Time label of each edge.
    """
    by:       tuple
    key:      tuple
    edge_ids: np.ndarray
    ranks:    np.ndarray
    times:    np.ndarray

    def value(self, column: str):
        """The key value of one ``by`` column."""
        return self.key[self.by.index(column)]

    def by_time(self) -> dict:
        """``{str(time): [edge ids]}`` in time order; several edges at one time keep
        the input order."""
        out: dict = {}
        for t, e in zip(self.times.tolist(), self.edge_ids.tolist()):
            out.setdefault(str(t), []).append(e)
        return out


class EdgeCatalog:
    """Every edge of one accounting structure, by name and by series.

    Attributes
    ----------
    frame     The edge index with decoded sector/entity/region columns
              (:func:`expand_edge_index`); read-only by contract.
    edge_ids  ``frame["edge_id"]`` as int64, in frame order.
    times     Every time label, sorted (numeric labels by value, the rest by text).
    """

    def __init__(self, edge_index: pd.DataFrame, node_index: pd.DataFrame) -> None:
        self._edge_index = edge_index
        self._node_index = node_index
        self.frame    = expand_edge_index(edge_index, node_index)
        dup = self.frame.duplicated(list(SERIES_KEY) + ["time"], keep=False)
        if dup.any():
            raise ValueError(
                f"edge index holds {int(dup.sum())} edges that repeat a (from_id, to_id, "
                f"valuation, time); edge ids "
                f"{self.frame.loc[dup, 'edge_id'].tolist()[:10]}")
        self.edge_ids = self.frame["edge_id"].to_numpy(dtype=np.int64)
        self._pos     = pd.Index(self.edge_ids)
        self._same: dict = {}

    # ---- naming ---------------------------------------------------------

    @cached_property
    def _key_arr(self) -> np.ndarray:
        return self.frame[_KEY_COLS].to_numpy(dtype=str)

    @cached_property
    def _lookup(self) -> dict:
        return {tuple(row): int(eid) for row, eid in zip(self._key_arr, self.edge_ids)}

    def key_of(self, edge_id: int) -> EdgeKey:
        """The :class:`EdgeKey` of an edge."""
        return EdgeKey(*self._key_arr[self._pos.get_loc(int(edge_id))])

    def edge_id(self, key) -> int | None:
        """The edge named by an :class:`EdgeKey` or an 8-tuple; None for no such edge."""
        return self._lookup.get(tuple(key))

    # ---- selector support (the params resolver) ---------------------------

    @cached_property
    def _field_values(self) -> dict:
        return {col: sorted(str(v) for v in self.frame[col].unique())
                for col in _KEY_COLS}

    def field_values(self, col: str) -> list:
        """The sorted distinct values of one key column."""
        return self._field_values[col]

    @cached_property
    def _masks(self) -> dict:
        cache: dict = {}
        arrays = {col: self.frame[col].to_numpy(dtype=str) for col in _KEY_COLS}
        for col, arr in arrays.items():
            for val in np.unique(arr):
                cache[(col, val)] = arr == val
        return cache

    def value_mask(self, col: str, value: str):
        """The bool mask (frame order) of ``frame[col] == value``; None for a value no
        edge carries."""
        return self._masks.get((col, value))

    def same_mask(self, col: str, counterpart: str) -> np.ndarray:
        """The bool mask (frame order) of ``frame[col] == frame[counterpart]``, built
        once per column pair."""
        key = (col, counterpart)
        if key not in self._same:
            self._same[key] = (self.frame[col].to_numpy(dtype=str)
                               == self.frame[counterpart].to_numpy(dtype=str))
        return self._same[key]

    # ---- series -----------------------------------------------------------

    @cached_property
    def times(self) -> list:
        return sorted(set(self.frame["time"].tolist()), key=_time_sort_key)

    @cached_property
    def _rank(self) -> np.ndarray:
        return pd.Index(self.times).get_indexer(self.frame["time"].to_numpy())

    def _positions(self, edge_ids) -> np.ndarray:
        ids = np.asarray(edge_ids, dtype=np.int64)
        pos = self._pos.get_indexer(ids)
        if (pos < 0).any():
            raise KeyError(f"edge ids not in the catalog: {ids[pos < 0][:5].tolist()}")
        return pos

    def _codes(self, pos: np.ndarray, by, *, sort_keys: bool, as_str: bool) -> np.ndarray:
        """Group number of each position: by first appearance, or in sorted key order."""
        cols = {}
        for c in by:
            col = self.frame[c].astype(str) if as_str else self.frame[c]
            cols[c] = col.to_numpy()[pos]
        grouped = pd.DataFrame(cols).groupby(list(by), sort=sort_keys, dropna=False)
        return grouped.ngroup().to_numpy()

    @staticmethod
    def _runs(pos: np.ndarray, codes: np.ndarray, order: np.ndarray) -> tuple:
        """Positions and group codes in ``order``, and the start of every run of one
        code (the last entry is the end)."""
        pos, codes = pos[order], codes[order]
        starts = np.concatenate(([0], np.flatnonzero(np.diff(codes)) + 1, [pos.size]))
        return pos, starts

    def series(self, edge_ids, by=SERIES_KEY, *, sort_keys: bool = False) -> list:
        """Group edges into time series, one :class:`EdgeSeries` per distinct ``by`` key.

        Series come in the order their first edge appears in ``edge_ids`` (or in sorted
        key order with ``sort_keys``); the edges of a series are ordered by global time
        rank. The default key is one ``(from_id, to_id, valuation)`` flow over the
        periods.
        """
        pos = self._positions(edge_ids)
        if pos.size == 0:
            return []
        codes = self._codes(pos, by, sort_keys=sort_keys, as_str=False)
        order = np.lexsort((self._rank[pos], codes))
        pos, starts = self._runs(pos, codes, order)
        key_cols = [self.frame[c].to_numpy()[pos[starts[:-1]]] for c in by]
        time_arr = self.frame["time"].to_numpy()
        return [
            EdgeSeries(
                by       = tuple(by),
                key      = tuple(col[i] for col in key_cols),
                edge_ids = self.edge_ids[pos[a:b]],
                ranks    = self._rank[pos[a:b]],
                times    = time_arr[pos[a:b]],
            )
            for i, (a, b) in enumerate(zip(starts[:-1], starts[1:]))
        ]

    def group(self, edge_ids, by) -> dict:
        """``{key tuple: edge ids}`` of ``edge_ids`` grouped by the ``by`` columns as
        text, keys in sorted order and edges in the input order."""
        pos = self._positions(edge_ids)
        if pos.size == 0:
            return {}
        codes = self._codes(pos, by, sort_keys=True, as_str=True)
        order = np.argsort(codes, kind="stable")
        pos, starts = self._runs(pos, codes, order)
        key_cols = [self.frame[c].astype(str).to_numpy()[pos[starts[:-1]]] for c in by]
        return {
            tuple(col[i] for col in key_cols): self.edge_ids[pos[a:b]]
            for i, (a, b) in enumerate(zip(starts[:-1], starts[1:]))
        }

    def series_any(self, flag_by_edge_id) -> np.ndarray:
        """Bool mask by edge id (length ``max(edge_id) + 1``): True for every edge whose
        ``(from_id, to_id, valuation)`` series holds at least one flagged edge.
        ``flag_by_edge_id`` is a bool array indexed by edge id."""
        n = int(self.edge_ids.max()) + 1 if self.edge_ids.size else 0
        mask = np.zeros(n, dtype=bool)
        if not self.edge_ids.size:
            return mask
        codes = self._codes(np.arange(self.edge_ids.size), SERIES_KEY,
                            sort_keys=False, as_str=False)
        flagged = np.asarray(flag_by_edge_id, dtype=bool)[self.edge_ids]
        seen = np.bincount(codes, weights=flagged.astype(float)) > 0
        mask[self.edge_ids] = seen[codes]
        return mask


def _time_sort_key(t):
    try:
        return (0, int(t))
    except (ValueError, TypeError):
        return (1, str(t))


def edge_catalog(acc) -> EdgeCatalog:
    """The catalog of ``acc``, built on first use and kept on the acc object, so its
    lifetime is the acc's. A replaced ``edge_index`` or ``node_index`` rebuilds it."""
    cat = getattr(acc, "_edge_catalog", None)
    if (cat is None or cat._edge_index is not acc.edge_index
            or cat._node_index is not acc.node_index):
        cat = EdgeCatalog(acc.edge_index, acc.node_index)
        acc._edge_catalog = cat
    return cat
