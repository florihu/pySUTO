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
    """Decode the endpoints of every edge into sector, entity and region columns.

    Parameters
    ----------
    edge_index : pandas.DataFrame
        The edge index, with ``from_id`` and ``to_id`` columns.
    node_index : pandas.DataFrame
        The node index, with ``sector``, ``entity`` and ``region`` columns, indexed
        by node id.

    Returns
    -------
    pandas.DataFrame
        A copy of ``edge_index`` with the index reset and the columns
        ``sector_from``, ``entity_from``, ``region_from``, ``sector_to``,
        ``entity_to`` and ``region_to`` added.
    """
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
    """The eight fields that name an edge, in the column order of ``A_FIELDS``.

    Parameters
    ----------
    sector_from, entity_from, region_from : str
        The source node of the edge.
    sector_to, entity_to, region_to : str
        The target node of the edge.
    time : str
        The time label.
    valuation : str
        The valuation of the edge.
    """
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

    Parameters
    ----------
    by : tuple
        The columns that name the series.
    key : tuple
        The values of the ``by`` columns (read one by name with :meth:`value`).
    edge_ids : numpy.ndarray
        Edge ids, int64, ordered by ``ranks`` (ties keep the input order).
    ranks : numpy.ndarray
        Global time rank of each edge (position in :attr:`EdgeCatalog.times`).
    times : numpy.ndarray
        Time label of each edge.
    """
    by:       tuple
    key:      tuple
    edge_ids: np.ndarray
    ranks:    np.ndarray
    times:    np.ndarray

    def value(self, column: str):
        """Return the key value of one ``by`` column.

        Parameters
        ----------
        column : str
            A name of ``by``.

        Returns
        -------
        object
            The value of ``key`` at the position of ``column`` in ``by``.
        """
        return self.key[self.by.index(column)]

    def by_time(self) -> dict:
        """Map each time label to the edge ids at that time.

        Returns
        -------
        dict
            ``{str(time): [edge ids]}`` in time order; several edges at one time keep
            the input order.
        """
        out: dict = {}
        for t, e in zip(self.times.tolist(), self.edge_ids.tolist()):
            out.setdefault(str(t), []).append(e)
        return out


class EdgeCatalog:
    """Every edge of one accounting structure, by name and by series.

    Parameters
    ----------
    edge_index : pandas.DataFrame
        The edge index of the structure.
    node_index : pandas.DataFrame
        The node index of the structure.

    Attributes
    ----------
    frame : pandas.DataFrame
        The edge index with decoded sector/entity/region columns
        (:func:`expand_edge_index`); read-only by contract.
    edge_ids : numpy.ndarray
        ``frame["edge_id"]`` as int64, in frame order.
    times : list
        Every time label, sorted (numeric labels by value, the rest by text).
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
        """Return the name of an edge.

        Parameters
        ----------
        edge_id : int
            An edge id of the catalog.

        Returns
        -------
        EdgeKey
            The eight fields that name the edge.
        """
        return EdgeKey(*self._key_arr[self._pos.get_loc(int(edge_id))])

    def edge_id(self, key) -> int | None:
        """Return the edge that an :class:`EdgeKey` names.

        Parameters
        ----------
        key : EdgeKey or tuple
            An ``EdgeKey`` or an 8-tuple in its field order.

        Returns
        -------
        int or None
            The edge id; ``None`` for no such edge.
        """
        return self._lookup.get(tuple(key))

    # ---- selector support (the params resolver) ---------------------------

    @cached_property
    def _field_values(self) -> dict:
        return {col: sorted(str(v) for v in self.frame[col].unique())
                for col in _KEY_COLS}

    def field_values(self, col: str) -> list:
        """Return the sorted distinct values of one key column.

        Parameters
        ----------
        col : str
            A field of :class:`EdgeKey`.

        Returns
        -------
        list of str
            The distinct values of the column, as text, sorted.
        """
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
        """Return the mask of the edges that carry a value in a key column.

        Parameters
        ----------
        col : str
            A field of :class:`EdgeKey`.
        value : str
            The value to match.

        Returns
        -------
        numpy.ndarray or None
            The bool mask (frame order) of ``frame[col] == value``; ``None`` for a
            value no edge carries.
        """
        return self._masks.get((col, value))

    def same_mask(self, col: str, counterpart: str) -> np.ndarray:
        """Return the mask of the edges whose two key columns agree.

        Built once per column pair.

        Parameters
        ----------
        col : str
            A field of :class:`EdgeKey`.
        counterpart : str
            The field to compare it with.

        Returns
        -------
        numpy.ndarray
            The bool mask (frame order) of ``frame[col] == frame[counterpart]``.
        """
        key = (col, counterpart)
        if key not in self._same:
            self._same[key] = (self.frame[col].to_numpy(dtype=str)
                               == self.frame[counterpart].to_numpy(dtype=str))
        return self._same[key]

    # ---- series -----------------------------------------------------------

    @cached_property
    def times(self) -> list:
        """The distinct time labels of the catalog, in time order.

        Returns
        -------
        list of str
            Labels that read as integers come first, in numeric order; any other
            label follows, in text order.
        """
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

        Parameters
        ----------
        edge_ids : array_like
            The edge ids to group; each must be in the catalog.
        by : tuple of str, default ``SERIES_KEY``
            The columns that name a series.
        sort_keys : bool, default False
            Order the series by sorted key instead of by first appearance.

        Returns
        -------
        list of EdgeSeries
            One series per distinct key; empty for no edge ids.

        Raises
        ------
        KeyError
            If an edge id is not in the catalog.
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
        """Group edges by the text of the ``by`` columns.

        Parameters
        ----------
        edge_ids : array_like
            The edge ids to group; each must be in the catalog.
        by : sequence of str
            The columns to group by.

        Returns
        -------
        dict
            ``{key tuple: edge ids}`` with the keys in sorted order and the edges in
            the input order.

        Raises
        ------
        KeyError
            If an edge id is not in the catalog.
        """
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
        """Flag every edge whose series holds at least one flagged edge.

        Parameters
        ----------
        flag_by_edge_id : array_like
            A bool array indexed by edge id.

        Returns
        -------
        numpy.ndarray
            A bool mask by edge id (length ``max(edge_id) + 1``): True for every edge
            whose ``(from_id, to_id, valuation)`` series holds a flagged edge.
        """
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
    """Return the edge catalog of an accounting structure.

    The catalog is built on first use and kept on the acc object, so its lifetime is
    the acc's. A replaced ``edge_index`` or ``node_index`` rebuilds it.

    Parameters
    ----------
    acc : AccountingStructure
        The structure whose edges the catalog names.

    Returns
    -------
    EdgeCatalog
        The catalog of ``acc``.
    """
    cat = getattr(acc, "_edge_catalog", None)
    if (cat is None or cat._edge_index is not acc.edge_index
            or cat._node_index is not acc.node_index):
        cat = EdgeCatalog(acc.edge_index, acc.node_index)
        acc._edge_catalog = cat
    return cat
