"""
ledger.py
=========
``PriorLedger`` — the one place a Stage-2 prior is written.

Every imputer reads ``ledger.f`` / ``ledger.sigma`` and writes through
:meth:`PriorLedger.write` (or :meth:`PriorLedger.write_many`). The ledger enforces,
at write time, the rules a prior obeys:

* **no overwrite** — an edge that already holds a value is never rewritten, so the
  first writer in cascade order keeps it;
* **finite and non-negative** — a written value is finite and its σ finite and ≥ 0,
  or the write raises ``ValueError`` (a NaN value would leave the edge missing yet
  logged; a NaN or negative σ would enter ``sigma_agg``);
* **within bounds** — a written value is clipped to the edge's ``[lower, upper]`` at
  the write, after the finite check on the proposed value: the clip warns, widens σ to
  the clip gap, ``Lp(σ, |val − clipped|)`` with the ledger's exponent ``p``, and logs the
  clipped value and the widened σ. A writer that needs the clipped value before it
  derives σ (the network imputer's cv cap) calls :meth:`PriorLedger.bound` first; the
  value it then writes lies inside the bounds, so σ is widened once (GLOSSARY.md
  "Bounds-clip");
* **writer scope** — an imputer writes only inside the scope it declares
  (:meth:`BaseImputer.writer_scope`); scopes may overlap, the cascade order decides
  precedence (GLOSSARY.md "Writer scope");
* **assumed absent stays unwritten** — a primary a relaxed recipe close counted as 0
  (ADR 0010) is refused to every later imputer except the last-resort one
  (``open(..., last_resort=True)``): the prior would hold both the close's 0 and the
  later value. The refusal is silent, as for no-overwrite.

A write outside scope raises :class:`ScopeError` under ``strict_scope=True`` (tests)
and is logged at WARNING and dropped otherwise (production). The check is at write
time, not post hoc, because a post-hoc drop cannot undo a value an imputer already
propagated into its own later fills.

The ledger also stamps the imputer id and the cascade pass onto each log entry.
"""

from __future__ import annotations

import warnings

import numpy as np

from pysuto.logging import get_logger
from pysuto.lp import P_DEFAULT, lp_combine, lp_combine_axis

from .base import BaseImputer, _log

logger = get_logger(__name__)


class ScopeError(RuntimeError):
    """An imputer wrote an edge outside its declared writer scope."""


def _check_written(vals: np.ndarray, sigs: np.ndarray, imputer_id: str) -> None:
    """Raise ``ValueError`` unless every value is finite and every σ finite and ≥ 0."""
    bad_v = ~np.isfinite(vals)
    with np.errstate(invalid="ignore"):
        bad_s = ~np.isfinite(sigs) | (sigs < 0)
    if bad_v.any() or bad_s.any():
        raise ValueError(
            f"imputer {imputer_id!r} wrote {int(bad_v.sum())} non-finite value(s) and "
            f"{int(bad_s.sum())} non-finite or negative sigma(s)"
        )


class PriorLedger:
    """The prior under construction: ``f``, ``sigma`` and the entries written to them.

    ``f`` and ``sigma`` are held by reference and filled in place.

    Parameters
    ----------
    f, sigma : numpy.ndarray
        Float64 prior value and σ, shape ``(n_edges,)``; NaN = not yet written.
    bounds : object
        The edge bounds, with per-edge ``l`` and ``u`` arrays (``acc.bounds``), read at
        write time.
    strict_scope : bool, default False
        Raise :class:`ScopeError` on an out-of-scope write instead of dropping it.
    edge_label : callable or None, default None
        ``edge_label(e) -> str`` names an edge in the clip warning. ``None`` leaves the
        edge unnamed.
    p : float, default ``P_DEFAULT``
        The Lp exponent that widens σ to the clip gap at a write.
    """

    def __init__(self, f: np.ndarray, sigma: np.ndarray, bounds,
                 strict_scope: bool = False, edge_label=None,
                 p: float = P_DEFAULT) -> None:
        self.p = float(p)
        self.f = f
        self.sigma = sigma
        self._bounds = bounds
        self._edge_label = edge_label
        self.strict_scope = bool(strict_scope)
        self._scope: np.ndarray | None = None
        self._imputer_id = ""
        self._pass: int | None = None
        self._entries: list[dict] = []
        self._absent: set[int] = set()    # primaries a relaxed close counted as 0
        self._last_resort = False

    # -- writer lifecycle ---------------------------------------------------

    def open(self, imputer_id: str, pass_no: int | None, scope: np.ndarray,
             last_resort: bool = False) -> None:
        """Start a step: subsequent writes belong to ``imputer_id`` inside ``scope``.

        Parameters
        ----------
        imputer_id : str
            The imputer id stamped on each log entry.
        pass_no : int or None
            The cascade pass stamped on each log entry; ``None`` for a terminal step.
        scope : numpy.ndarray
            Bool, shape ``(n_edges,)``; the edges the step may write.
        last_resort : bool, default False
            Let the step write edges a relaxed close counted as absent (the flat
            prior, which must leave no edge missing).

        Raises
        ------
        ValueError
            If ``scope`` is not a bool array of the shape of ``f``.
        """
        scope = np.asarray(scope)
        if scope.dtype != bool or scope.shape != self.f.shape:
            raise ValueError(
                f"writer scope of {imputer_id!r} must be a bool array of shape "
                f"{self.f.shape}; got {scope.dtype} {scope.shape}"
            )
        self._scope = scope
        self._imputer_id = imputer_id
        self._pass = pass_no
        self._last_resort = bool(last_resort)
        self._entries = []

    def close(self) -> list[dict]:
        """End the step and return its log entries.

        Returns
        -------
        list of dict
            The entries of the step, stamped with imputer id and pass.
        """
        entries, self._entries = self._entries, []
        self._scope = None
        return entries

    def in_scope(self, e: int) -> bool:
        """Say whether the open writer may write an edge; it records nothing.

        Parameters
        ----------
        e : int
            The edge id.

        Returns
        -------
        bool
            True when ``e`` is inside the scope of the open step.
        """
        return bool(self._scope[e])

    # -- writes -------------------------------------------------------------

    def write(
        self, e: int, val: float, sig: float, step: int, method: str,
        sources, coeffs, desc: str = "", param_id: str | None = None,
        relaxed: bool = False, assumed_absent=(),
    ) -> bool:
        """Write one edge, clipping the value to its bounds and widening σ to the gap.

        See :meth:`bound` for the clip.

        Parameters
        ----------
        e : int
            The edge id.
        val : float
            The value; it must be finite.
        sig : float
            The σ; it must be finite and non-negative.
        step : int
            The step number, logged.
        method : str
            The method name, logged.
        sources : sequence of int
            The edge ids the value derives from, logged.
        coeffs : sequence of float
            The coefficients of the sources, logged.
        desc : str, default ""
            A description, logged.
        param_id : str or None, default None
            The param id the value derives from, logged.
        relaxed : bool, default False
            Tag a relaxed recipe close (provenance only; the arrays are unaffected).
        assumed_absent : sequence of int, default ()
            The primary edges that close counted as 0 (provenance only).

        Returns
        -------
        bool
            True when written; False when the edge already held a value (checked
            first, as no-overwrite) or (non-strict) lay outside scope.

        Raises
        ------
        ValueError
            If ``val`` or ``sig`` is not finite, or ``sig`` is negative.
        ScopeError
            If the edge is outside scope under ``strict_scope``.
        """
        proposed = val
        if not np.isnan(self.f[e]):
            return False
        if e in self._absent and not self._last_resort:
            return False
        if not self._scope[e]:
            self._reject(1, e)
            return False
        _check_written(np.asarray([val]), np.asarray([sig]), self._imputer_id)
        val, sig, clipped = self.bound(e, val, sig, widen_p=self.p)
        if clipped:
            self._warn_clip(e, float(proposed), float(val), step)
        self.f[e] = val
        self.sigma[e] = sig
        self._absent.update(int(i) for i in assumed_absent)
        self._append(_log(int(e), step, method, sources, coeffs, val, sig, desc,
                          param_id, relaxed, list(assumed_absent)))
        return True

    def write_many(
        self, edges: np.ndarray, vals: np.ndarray, sigs: np.ndarray, step: int,
        method: str, desc: str = "", param_id: str | None = None,
        sources: list | None = None, coeffs: list | None = None,
    ) -> int:
        """Write many edges at once (vectorised).

        Edges already holding a value are skipped; out-of-scope ones raise or drop, and
        out-of-bounds values are clipped with σ widened to the clip gap, as in
        :meth:`write`.

        Parameters
        ----------
        edges : numpy.ndarray
            The edge ids.
        vals : numpy.ndarray
            One value per edge.
        sigs : numpy.ndarray
            One σ per edge.
        step : int
            The step number, logged.
        method : str
            The method name, logged.
        desc : str, default ""
            A description, logged.
        param_id : str or None, default None
            The param id the values derive from, logged.
        sources : list or None, default None
            One list of source edge ids per edge; empty for every edge when omitted.
        coeffs : list or None, default None
            One list of coefficients per edge; empty for every edge when omitted.

        Returns
        -------
        int
            The number of edges written.

        Raises
        ------
        ValueError
            If a value or σ is not finite, or a σ is negative.
        ScopeError
            If an edge is outside scope under ``strict_scope``.
        """
        edges = np.asarray(edges, dtype=np.int64)
        vals = np.asarray(vals, dtype=np.float64)
        sigs = np.asarray(sigs, dtype=np.float64)
        free = np.isnan(self.f[edges])
        if self._absent and not self._last_resort:
            free &= ~np.isin(edges, list(self._absent))
        ok = self._scope[edges]
        if not (ok | ~free).all():
            bad = free & ~ok
            self._reject(int(bad.sum()), int(edges[bad][0]))
        keep = ok & free
        if not keep.all():
            edges, vals, sigs = edges[keep], vals[keep], sigs[keep]
            if sources is not None:
                sources = [s for s, k in zip(sources, keep) if k]
            if coeffs is not None:
                coeffs = [c for c, k in zip(coeffs, keep) if k]
        _check_written(vals, sigs, self._imputer_id)
        lo, hi = self._bounds.l[edges], self._bounds.u[edges]
        clipped_vals = np.minimum(np.maximum(vals, lo), hi)
        was_clipped  = clipped_vals != vals
        for i in np.flatnonzero(was_clipped):
            self._warn_clip(int(edges[i]), float(vals[i]), float(clipped_vals[i]), step)
        gap  = np.abs(vals - clipped_vals)
        wide = lp_combine_axis(np.stack([sigs, gap]), self.p, axis=0)
        sigs = np.where(was_clipped, wide, sigs)
        vals = clipped_vals
        self.f[edges] = vals
        self.sigma[edges] = sigs
        for i, (e, v, s) in enumerate(zip(edges, vals, sigs)):
            self._append(_log(
                int(e), step, method,
                [] if sources is None else sources[i],
                [] if coeffs is None else coeffs[i],
                v, s, desc, param_id,
            ))
        return int(edges.size)

    def bound(self, e: int, val: float, sig: float,
              widen_p: float | None = None) -> tuple[float, float, bool]:
        """Hold a value to the bounds of an edge: the clip rule.

        ``widen_p=p`` widens σ to the clip gap, ``Lp(σ, |val − clipped|)`` with exponent
        ``p``: a clipped fill is a saturated estimate, not a precise bound.
        ``widen_p=None`` keeps σ. It writes nothing; :meth:`write` widens by the ledger's
        own ``p``, and accepts the result unchanged because a bounded value is inside the
        bounds.

        Parameters
        ----------
        e : int
            The edge id.
        val : float
            The proposed value.
        sig : float
            The proposed σ.
        widen_p : float or None, default None
            The Lp exponent that widens σ to the clip gap; ``None`` keeps σ.

        Returns
        -------
        val : float
            The value held to the bounds.
        sig : float
            The σ, widened when clipped and ``widen_p`` is given.
        was_clipped : bool
            True when ``val`` lay outside the bounds.
        """
        val, sig = float(val), float(sig)
        clipped = float(min(max(val, self._bounds.l[e]), self._bounds.u[e]))
        if clipped == val:
            return val, sig, False
        if widen_p is not None:
            sig = lp_combine([sig, abs(val - clipped)], widen_p)
        return clipped, sig, True

    # -- internals ----------------------------------------------------------

    def _warn_clip(self, e: int, val: float, clipped: float, step: int) -> None:
        label = f" ({self._edge_label(e)})" if self._edge_label is not None else ""
        warnings.warn(
            f"step {step} ({self._imputer_id}): edge {e}{label}: imputed {val:.4g} "
            f"clipped to {clipped:.4g} (bounds [{float(self._bounds.l[e]):.4g}, "
            f"{float(self._bounds.u[e]):.4g}])",
            UserWarning, stacklevel=3,
        )

    def _append(self, entry: dict) -> None:
        entry["imputer_id"] = self._imputer_id
        entry["pass"] = self._pass
        self._entries.append(entry)

    def _reject(self, n: int, first_edge: int) -> None:
        msg = (f"imputer {self._imputer_id!r} wrote {n} edge(s) outside its writer "
               f"scope (first: edge {first_edge})")
        if self.strict_scope:
            raise ScopeError(msg)
        logger.warning("%s; dropped", msg)


def run_imputer(imputer: BaseImputer, f: np.ndarray, sigma: np.ndarray, step: int,
                acc, pass_no: int | None = None,
                strict_scope: bool = True, p: float = P_DEFAULT) -> list[dict]:
    """Run one prepared imputer once on ``f`` / ``sigma``.

    The single-imputer entry point of tests and one-off scripts (the engine shares
    one ledger across its steps). Strict by default, unlike the engine: a script
    that runs one imputer wants a scope breach to stop it.

    Parameters
    ----------
    imputer : BaseImputer
        Already prepared (and attached, where it needs the aggregation).
    f, sigma : numpy.ndarray
        The prior, filled in place.
    step : int
        Logged on each entry.
    acc : AccountingStructure
        Passed to ``imputer.writer_scope`` and ``imputer.impute``; its ``bounds`` clip
        the writes.
    pass_no : int or None, default None
        Logged on each entry.
    strict_scope : bool, default True
        Raise :class:`ScopeError` instead of dropping an out-of-scope write.
    p : float, default ``P_DEFAULT``
        The Lp exponent of the ledger's clip widening.

    Returns
    -------
    list of dict
        The log entries of the step.
    """
    ledger = PriorLedger(f, sigma, acc.bounds, strict_scope=strict_scope, p=p)
    ledger.open(imputer.id, pass_no, imputer.writer_scope(acc))
    imputer.impute(ledger, step, acc)
    return ledger.close()
