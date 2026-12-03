"""tidyview.py
=============
The base of the Stage-6 tables: what :class:`pysuto.psut.PSUT` and
:class:`pysuto.piot.PIOT` share.

A :class:`TidyView` is a tidy ``table`` with ``period`` and ``valuation``
columns, the ``nodes`` it is labelled from, the ``valuations`` present, the
``primary`` one, and one :class:`Provenance` value. It selects periods, resolves
``(period, valuation)`` defaults, prints itself and draws a Sankey through
:mod:`pysuto.diag.psut`. A subclass holds only its own tables and views.

:class:`Provenance` is the lineage of a view as one frozen value: a derived view
(``at``, ``aggregate``, ``to_piot``) carries the same record or one step longer,
so a new field is one edit here. Persistence is
:class:`pysuto.registry.PsutRunRegistry`; a PIOT is never persisted (ADR 0037).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import pandas as pd


@dataclass(frozen=True)
class Provenance:
    """Where a view came from.

    Parameters
    ----------
    acc_id : str, default ``""``
        The accounting structure's id; empty for a hand-built view.
    acc_ref : mapping
        The acc input entry the const run names; copied on construction.
    opt_run_id : str or None
        The optimiser run; ``None`` for an in-memory handoff.
    const_run_id : str or None
        The constraint run; ``None`` for an in-memory handoff.
    aggregation : sequence of dict, default ``()``
        The ``aggregate`` calls applied so far, oldest first.

    Attributes
    ----------
    acc_id : str
        The accounting structure's id; empty for a hand-built view.
    acc_ref : dict
        The acc input entry the const run names (``{id, version, ...}``);
        copied on construction, empty for an in-memory handoff.
    opt_run_id, const_run_id : str or None
        The optimiser and constraint runs; ``None`` for an in-memory handoff.
    aggregation : tuple of dict
        The ``aggregate`` calls applied so far, oldest first; empty for the
        structure's own resolution.
    """

    acc_id:       str = ""
    acc_ref:      Mapping = field(default_factory=dict)
    opt_run_id:   Optional[str] = None
    const_run_id: Optional[str] = None
    aggregation:  tuple = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "acc_ref", dict(self.acc_ref or {}))
        object.__setattr__(self, "aggregation", tuple(self.aggregation or ()))

    def with_step(self, step: dict) -> "Provenance":
        """Return this record with one more ``aggregate`` step.

        Parameters
        ----------
        step : dict
            The ``aggregate`` call to append.

        Returns
        -------
        Provenance
            The new record; this one is unchanged.
        """
        return Provenance(self.acc_id, self.acc_ref, self.opt_run_id,
                          self.const_run_id, self.aggregation + (step,))


class TidyView:
    """A tidy table over periods and valuations with provenance.

    Parameters
    ----------
    table : pandas.DataFrame
        Carries at least ``period``, ``valuation``, ``block`` and ``val``.
    nodes : pandas.DataFrame
        The node universe the views are labelled from.
    valuations : sequence of str
        Every valuation in the table.
    primary : str
        The valuation the views default to; one of ``valuations``.
    valuation_units : dict, optional
        ``{valuation: unit label}``; a valuation without an entry reads as ``kt``.
    provenance : Provenance, optional
        The lineage; an empty record when omitted.

    Raises
    ------
    ValueError
        If ``primary`` is not one of ``valuations``.

    Notes
    -----
    The Sankey renderer (:func:`pysuto.diag.sankey_tables`,
    ``sankey_figure``) reads ``table``, ``nodes``, ``valuations``, ``primary``,
    ``resolve``, ``unit_of``, ``provenance`` (and its ``acc_id``, ``opt_run_id``,
    ``aggregation`` forwards) and ``figure_name`` of every view; nothing else.

    Attributes
    ----------
    table : pandas.DataFrame
        Carries at least ``period``, ``valuation``, ``block`` and ``val``.
    nodes : pandas.DataFrame
        The node universe the views are labelled from.
    valuations, primary
        Every valuation in the table, and the one the views default to.
    valuation_units : dict
        ``{valuation: unit label}`` of the valuations whose roles the accounting
        structure bound (``kt`` for gross, ``kt <label>`` for content).
    provenance : Provenance
        The lineage; ``acc_id``, ``acc_ref``, ``opt_run_id``, ``const_run_id`` and
        ``aggregation`` read through to it.
    """

    figure_name = "Sankey"

    def __init__(
        self,
        table: pd.DataFrame,
        nodes: pd.DataFrame,
        *,
        valuations:      Sequence[str],
        primary:         str,
        valuation_units: Optional[dict] = None,
        provenance:      Optional[Provenance] = None,
    ) -> None:
        if primary not in valuations:
            raise ValueError(f"primary {primary!r} is not one of {list(valuations)}")
        self.table           = table.reset_index(drop=True)
        self.nodes           = nodes.reset_index(drop=True)
        self.valuations      = list(valuations)
        self.primary         = primary
        self.valuation_units = dict(valuation_units or {})
        self.provenance      = provenance if provenance is not None else Provenance()

    def _derive(self, table: pd.DataFrame, nodes: Optional[pd.DataFrame] = None,
                provenance: Optional[Provenance] = None):
        """The same view over ``table`` (and, if given, ``nodes`` and
        ``provenance``); every other attribute is shared."""
        new = copy.copy(self)
        new.table = table.reset_index(drop=True)
        new.valuations      = list(self.valuations)
        new.valuation_units = dict(self.valuation_units)
        if nodes is not None:
            new.nodes = nodes.reset_index(drop=True)
        if provenance is not None:
            new.provenance = provenance
        return new

    @property
    def acc_id(self) -> str:
        """Return the accounting structure's id.

        Returns
        -------
        str
            The value of ``provenance.acc_id``.
        """
        return self.provenance.acc_id

    @property
    def acc_ref(self) -> dict:
        """Return the acc input entry the const run names.

        Returns
        -------
        dict
            The value of ``provenance.acc_ref``.
        """
        return self.provenance.acc_ref

    @property
    def opt_run_id(self) -> Optional[str]:
        """Return the optimiser run the view comes from.

        Returns
        -------
        str or None
            The value of ``provenance.opt_run_id``.
        """
        return self.provenance.opt_run_id

    @property
    def const_run_id(self) -> Optional[str]:
        """Return the constraint run the view comes from.

        Returns
        -------
        str or None
            The value of ``provenance.const_run_id``.
        """
        return self.provenance.const_run_id

    @property
    def aggregation(self) -> list:
        """Return the ``aggregate`` calls applied so far, oldest first.

        Returns
        -------
        list
            The steps of ``provenance.aggregation``; empty for the structure's own
            resolution.
        """
        return list(self.provenance.aggregation)

    def periods(self) -> list:
        """Return the sorted period labels present in the table.

        Returns
        -------
        list of str
            The period labels.
        """
        return sorted(self.table["period"].unique().tolist())

    def latest(self) -> str:
        """Return the latest period label of the table.

        Returns
        -------
        str
            The last of :meth:`periods`.
        """
        return self.periods()[-1]

    def resolve(self, period=None, valuation=None) -> tuple:
        """Return ``(period, valuation)`` with the defaults applied.

        The defaults are the latest period and the primary valuation; both are
        validated against the table.

        Parameters
        ----------
        period : str, optional
            A period label; the latest one when ``None``.
        valuation : str, optional
            A valuation; the primary one when ``None``.

        Returns
        -------
        tuple of str
            The resolved ``(period, valuation)``.

        Raises
        ------
        KeyError
            If either is not in the table.
        """
        period = self.latest() if period is None else str(period)
        if period not in self.periods():
            raise KeyError(
                f"period {period!r} not in {type(self).__name__}: {self.periods()}")
        valuation = self.primary if valuation is None else valuation
        if valuation not in self.valuations:
            raise KeyError(f"valuation {valuation!r} not in {type(self).__name__}: "
                           f"{self.valuations}")
        return period, valuation

    def unit_of(self, valuation: str) -> str:
        """Return the unit label of ``valuation``'s values.

        The label is ``kt`` for the gross valuation and ``kt <label>`` for the content
        one; a view built without the accounting structure's roles reads ``kt``.

        Parameters
        ----------
        valuation : str
            A valuation of the table.

        Returns
        -------
        str
            The unit label.
        """
        return self.valuation_units.get(valuation, "kt")

    def sankey(self, period=None, valuation=None, **spec):
        """Draw one (period, valuation) of this table as a Plotly Sankey.

        A PSUT gives the bipartite supply-use view (processes and commodities as
        nodes, the S/U rows as links), a PIOT the process network. Boundary blocks
        are their own nodes and every border-crossing flow (``region_crossed`` after
        ``aggregate(..., keep_crossings=True)``, or distinct regions) is a separate
        traded link. Plotly is imported in ``pysuto.diag.psut``, not here; the
        tables behind the figure are :func:`pysuto.diag.sankey_tables`.

        Parameters
        ----------
        period : str, optional
            A period label; the latest one when ``None``.
        valuation : str, optional
            A valuation; the primary one when ``None``.
        **spec
            Further fields of :class:`pysuto.diag.SankeySpec` (``title``,
            ``min_val``, ``split_traded``, ``unit``, ``layout``).

        Returns
        -------
        object
            The Plotly ``Figure``.
        """
        from .diag.psut import SankeySpec, sankey_figure   # lazy: consumer layer
        return sankey_figure(self, SankeySpec(period=period, valuation=valuation, **spec))

    def _repr_lead(self) -> str:
        """What a subclass puts before ``acc=`` in its repr."""
        return ""

    def __repr__(self) -> str:
        p = self.periods()
        span = f"{p[0]}..{p[-1]} ({len(p)})" if p else "none"
        counts = (self.table[self.table["valuation"] == self.primary]["block"]
                    .value_counts().sort_index().to_dict())
        agg = self.provenance.aggregation
        tail = f", aggregation={len(agg)} step(s)" if agg else ""
        return (f"{type(self).__name__}({self._repr_lead()}acc={self.acc_id!r}, "
                f"valuations={self.valuations}, primary={self.primary!r}, "
                f"periods={span}, rows={len(self.table)}, "
                f"blocks[{self.primary}]={counts}{tail})")
