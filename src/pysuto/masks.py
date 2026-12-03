"""
masks.py
========
Named boolean masks over an ``AccountingStructure``'s edge index.

A *mask* is a `(n_edges,)` boolean array aligned to ``acc.edge_index``. Masks
are used by:

  * :class:`~pysuto.impute.flat_prior.FlatPriorImputer` — per-mask CV ranges.
  * Constraint builders — restrict a constraint's edge scope to a named mask.
  * Datafeeds — restrict a feed to in-scope edges via ``edge_scope_mask`` in
    its meta file.

User entry points
-----------------
1. **CSV rules** — a long-format file with one row per (mask, include-or-exclude,
   wildcard selector) tuple. Schema::

       mask_name | logic   | sector_from | sector_to | region_from | region_to | valuation | time | entity_from | entity_to
       row       | include | *           | *         | ROW         | *         | *         | *    | *           | *
       row       | include | *           | *         | *           | ROW       | *         | *    | *           | *
       domestic  | include | *           | *         | *           | *         | *         | *    | *           | *
       domestic  | exclude | *           | *         | ROW         | *         | *         | *    | *           | *
       domestic  | exclude | *           | *         | *           | ROW       | *         | *    | *           | *

   - ``mask_name`` and ``logic`` are required. Every selector column is optional;
     missing or wildcard cells match everything. :data:`WILDCARD_VALUES` (``*``,
     empty, ``nan``, ``none``, case-folded, and a ``None`` cell) is the one wildcard
     set of the library, tested by :func:`is_wildcard`: it serves the bounds rules of
     an acc spec (:func:`match_selector`) and the params tables
     (:mod:`pysuto.relation.params`, which adds ``same``).
   - For a given ``mask_name``, ``include`` rows are OR-unioned, then
     ``exclude`` rows are AND-NOT'd. Row order within the file is preserved.
   - The same rows as records (one dict per row) are the ``masks`` entry of an
     acc spec (:meth:`MaskRuleSet.from_records`).

2. **Python API** — ``AccountingStructure.register_mask`` accepts a raw
   boolean array, or a callable receiving the expanded edge index and returning
   a boolean array.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Union

import numpy as np
import pandas as pd

from pysuto.logging import get_logger

_log = get_logger(__name__)


# Selector columns supported in masks.csv. Anything else in the file is ignored
# (so users can add a free-text "description" column without errors).
_SELECTOR_COLS: tuple[str, ...] = (
    "sector_from",
    "sector_to",
    "region_from",
    "region_to",
    "valuation",
    "time",
    "entity_from",
    "entity_to",
)

# Case-folded cell values that mean "match anything" for a selector: the one wildcard
# set of every selector (masks, acc-spec bounds, params tables). ``same`` is a params-only
# extension and is not in it.
WILDCARD_VALUES: frozenset[str] = frozenset({"*", "", "nan", "none"})


def is_wildcard(val: object) -> bool:
    """Return whether a selector cell matches everything.

    A wildcard is ``*``, the empty string, ``nan`` or ``none`` (stripped, case-folded),
    a ``None`` or a float NaN cell.

    Parameters
    ----------
    val : object
        The selector cell.

    Returns
    -------
    bool
        True if the cell is a wildcard.
    """
    return str(val).strip().lower() in WILDCARD_VALUES

MaskPredicate = Callable[[pd.DataFrame], np.ndarray]
MaskInput = Union[np.ndarray, MaskPredicate]


def _check_columns(columns, source: str) -> None:
    """Raise unless *columns* hold the required ``mask_name`` and ``logic``."""
    missing = {"mask_name", "logic"} - set(columns)
    if missing:
        raise ValueError(
            f"masks {source!r} is missing required columns: {sorted(missing)}. "
            f"Required: mask_name, logic; optional: {list(_SELECTOR_COLS)}"
        )


def match_selector(arr: np.ndarray, val: object) -> np.ndarray:
    """Compare a label array with one selector cell, a wildcard matching everything.

    Every value of :data:`WILDCARD_VALUES` (case-folded), a ``None`` and a NaN cell match
    everything. The mask rules, the bounds rules of an acc spec and the params resolver
    share it.

    Parameters
    ----------
    arr : numpy.ndarray
        The labels to test.
    val : object
        The selector cell.

    Returns
    -------
    numpy.ndarray
        Boolean array of the shape of ``arr``.
    """
    if is_wildcard(val):
        return np.ones(len(arr), dtype=bool)
    return arr == str(val).strip()


@dataclass(frozen=True)
class _MaskRule:
    name: str
    logic: str  # "include" or "exclude"
    selectors: dict[str, object]  # selector_col -> string value


class MaskRuleSet:
    """A collection of mask rules, resolvable against an edge index.

    Parameters
    ----------
    rules : list
        The include and exclude rules, in file order; build the set with
        :meth:`from_csv` or :meth:`from_records`.
    """

    def __init__(self, rules: list[_MaskRule]) -> None:
        self._rules = list(rules)

    @property
    def names(self) -> list[str]:
        """Return the mask names.

        Returns
        -------
        list of str
            The distinct names, in order of first appearance.
        """
        seen: list[str] = []
        for r in self._rules:
            if r.name not in seen:
                seen.append(r.name)
        return seen

    @classmethod
    def from_csv(cls, path: Union[str, Path]) -> "MaskRuleSet":
        """Read the rules from a ``masks.csv`` file.

        Parameters
        ----------
        path : str or pathlib.Path
            The file.

        Returns
        -------
        MaskRuleSet
            The rules, in file order.
        """
        return cls.from_records(read_masks_csv(path), source=str(path))

    @classmethod
    def from_records(cls, records: list[dict], source: str = "acc spec") -> "MaskRuleSet":
        """Build the rules from ``masks.csv``-shaped records.

        An absent or wildcard cell matches everything.

        Parameters
        ----------
        records : list of dict
            One dict per row (the ``masks`` entry of an acc spec).
        source : str, default "acc spec"
            Name of the origin, used in error messages.

        Returns
        -------
        MaskRuleSet
            The rules, in record order.
        """
        if not records:
            return cls([])
        df = pd.DataFrame(records).fillna("*")
        _check_columns(df.columns, source)

        rules: list[_MaskRule] = []
        for i, row in df.iterrows():
            name = str(row["mask_name"]).strip()
            if not name or is_wildcard(name):
                continue
            logic = str(row["logic"]).strip().lower()
            if logic not in ("include", "exclude"):
                raise ValueError(f"masks {source!r} row {i}: logic must be 'include' "
                                 f"or 'exclude', got {logic!r}")
            selectors = {
                col: str(row.get(col, "*")).strip()
                for col in _SELECTOR_COLS
                if col in df.columns
            }
            rules.append(_MaskRule(name=name, logic=logic, selectors=selectors))
        return cls(rules)

    def resolve(
        self,
        edge_index: pd.DataFrame,
        node_index: pd.DataFrame,
    ) -> dict[str, np.ndarray]:
        """Resolve every mask of this set against an edge index.

        Parameters
        ----------
        edge_index : pandas.DataFrame
            One row per edge, with ``from_id``, ``to_id``, ``valuation`` and ``time``.
        node_index : pandas.DataFrame
            One row per node, indexed by node id, with ``sector``, ``region`` and
            ``entity``.

        Returns
        -------
        dict
            ``{mask_name: bool_array}`` for every name in this set; each array has
            one entry per edge.
        """
        if not self._rules:
            return {}

        n_edges = len(edge_index)
        ni = node_index.loc[edge_index["from_id"].values]
        nj = node_index.loc[edge_index["to_id"].values]
        col_arrays: dict[str, np.ndarray] = {
            "sector_from": ni["sector"].values.astype(str),
            "sector_to":   nj["sector"].values.astype(str),
            "region_from": ni["region"].values.astype(str),
            "region_to":   nj["region"].values.astype(str),
            "entity_from": ni["entity"].values.astype(str),
            "entity_to":   nj["entity"].values.astype(str),
            "valuation":   edge_index["valuation"].values.astype(str),
            "time":        edge_index["time"].values.astype(str),
        }

        masks: dict[str, np.ndarray] = {
            name: np.zeros(n_edges, dtype=bool) for name in self.names
        }

        for rule in self._rules:
            row_mask = np.ones(n_edges, dtype=bool)
            for col, val in rule.selectors.items():
                row_mask &= match_selector(col_arrays[col], val)
            if not row_mask.any():
                _log.warning("MaskRuleSet.resolve: %r %s rule %r selects no edge "
                             "(a misspelt label?)", rule.name, rule.logic, rule.selectors)
            if rule.logic == "include":
                masks[rule.name] |= row_mask
            else:  # exclude
                masks[rule.name] &= ~row_mask

        for name, m in masks.items():
            _log.info(
                "MaskRuleSet.resolve: %r → %d / %d edges",
                name, int(m.sum()), n_edges,
            )
        return masks


def coerce_mask(
    name: str,
    mask: MaskInput,
    edge_index: pd.DataFrame,
    node_index: pd.DataFrame,
    n_edges: int,
) -> np.ndarray:
    """Normalise a user-supplied mask (array or callable) to a boolean array.

    ``AccountingStructure.register_mask`` uses it.

    Parameters
    ----------
    name : str
        The mask name, for error messages.
    mask : numpy.ndarray or callable
        A boolean array with one entry per edge, or a callable that takes the expanded
        edge index and returns such an array.
    edge_index : pandas.DataFrame
        The edge index of the accounting structure.
    node_index : pandas.DataFrame
        The node index of the accounting structure.
    n_edges : int
        The expected number of edges.

    Returns
    -------
    numpy.ndarray
        Boolean array of shape ``(n_edges,)``.

    Raises
    ------
    ValueError
        If the array does not have shape ``(n_edges,)``.
    """
    if callable(mask):
        # cycle: relation imports acc, which imports masks
        from pysuto.relation.param_relation import expand_edge_index

        ei_exp = expand_edge_index(edge_index, node_index)
        out = np.asarray(mask(ei_exp), dtype=bool)
    else:
        out = np.asarray(mask, dtype=bool)

    if out.shape != (n_edges,):
        raise ValueError(
            f"register_mask({name!r}): expected shape ({n_edges},), got {out.shape}"
        )
    return out


def read_masks_csv(path: Union[str, Path]) -> list[dict]:
    """``masks.csv`` as records: one dict per row, every cell a string, ``*`` if blank.

    The required columns are checked on the header, so a file without rows is checked
    too."""
    df = pd.read_csv(path, dtype=str, comment="#", keep_default_na=False,
                     na_values=[""]).fillna("*")
    _check_columns(df.columns, str(path))
    return df.to_dict("records")


def load_masks_csv(
    path: Union[str, Path],
    edge_index: pd.DataFrame,
    node_index: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Load a masks CSV and resolve it against an edge index in one call.

    Parameters
    ----------
    path : str or path-like
        The masks CSV file.
    edge_index : pandas.DataFrame
        One row per edge, with ``from_id``, ``to_id``, ``valuation`` and ``time``.
    node_index : pandas.DataFrame
        One row per node, with ``sector``, ``region`` and ``entity``.

    Returns
    -------
    dict
        ``{mask_name: bool_array}``, one boolean entry per edge.
    """
    return MaskRuleSet.from_csv(path).resolve(edge_index, node_index)
