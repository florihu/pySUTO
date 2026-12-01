"""optrun.py
=========
One opt run as the diagnostics read it: its year-local periods, the complete solution
assembled from them, the ``ConstraintRun`` it solved and the σ conditioning it used.

:func:`load_opt_run` follows an opt run's sidecar to its const parent and recorded
conditioning once; :meth:`OptRun.from_results` does the same for the live results of
``Solver.solve_all``. :class:`OptSolution` scatters every period's ``F_opt`` over its
``cols_t`` and its ``residuals`` / ``c_star`` over its ``rows_t`` into one ``(E,)`` and
two ``(M,)`` vectors; each edge and row belongs to exactly one period, so they carry no
placeholder (ADR 0042). A period without ``cols_t`` / ``rows_t`` (a run of the removed
full-vector path) raises: no run on disk needs that read path.

Public API
----------
- :class:`OptSolution` — ``periods`` (year-local ``OptimResult``) and the assembled ``F``,
  ``c_star``, ``residuals``
- :class:`OptRun` — a solution with its ``ConstraintRun``, conditioning and provenance
- :func:`load_opt_run` — opt registry → sidecar → const parent → conditioning
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional

import numpy as np

from ._conditioning import Conditioning
from .registry import ConstraintRunRegistry, OptimRunRegistry

if TYPE_CHECKING:
    from .constraints import ConstraintRun
    from .solver import OptimResult


@dataclass(frozen=True)
class OptSolution:
    """The solution of every period, year-local and assembled.

    ``periods`` holds each period's ``OptimResult`` (``F_opt`` over ``cols_t``,
    ``residuals`` / ``c_star`` over ``rows_t``, the period's ``a_prior`` and its
    telemetry); ``F`` ``(E,)``, ``c_star`` and ``residuals`` ``(M,)`` are the same
    values over the whole run."""
    periods:   "Dict[str, OptimResult]"
    F:         np.ndarray
    c_star:    np.ndarray
    residuals: np.ndarray

    @classmethod
    def from_periods(cls, periods: "Dict[str, OptimResult]",
                     constraint_run: "ConstraintRun") -> "OptSolution":
        """Scatter the periods into one ``F`` / ``c_star`` / ``residuals``."""
        n_rows, n_edges = constraint_run.G.shape
        F         = np.zeros(n_edges)
        c_star    = np.zeros(n_rows)
        residuals = np.zeros(n_rows)
        for t, r in periods.items():
            if r.cols_t is None or r.rows_t is None:
                raise ValueError(
                    f"period {t!r} has no cols_t / rows_t: it is a full-vector result "
                    "of the removed legacy path, and no year-local solution can be "
                    "assembled from it")
            F[r.cols_t]         = r.F_opt
            residuals[r.rows_t] = r.residuals
            c_star[r.rows_t]    = r.c_star
        return cls(periods=dict(periods), F=F, c_star=c_star, residuals=residuals)


@dataclass(frozen=True)
class OptRun:
    """An opt run with what a diagnostic needs of it: ``solution``, the ``const_run`` it
    solved and the ``conditioning`` (the σ floors) it used. ``opt_run_id`` and
    ``sidecar`` are ``None`` for a live run that is not persisted."""
    solution:     OptSolution
    const_run:    "ConstraintRun"
    conditioning: Conditioning
    opt_run_id:   Optional[str] = None
    sidecar:      Optional[dict] = None

    @classmethod
    def from_results(cls, results: "Dict[str, OptimResult]",
                     const_run: "ConstraintRun",
                     conditioning: Optional[Conditioning] = None) -> "OptRun":
        """A live run: the year-local ``results`` of ``Solver.solve_all`` and the
        ``ConstraintRun`` it consumed; ``conditioning`` ``None`` takes the library
        defaults."""
        return cls(OptSolution.from_periods(results, const_run), const_run,
                   conditioning if conditioning is not None else Conditioning())


def load_opt_run(opt_run_id: str, *, opt_dir: str, const_dir: str) -> OptRun:
    """Load opt run ``opt_run_id`` of ``opt_dir`` with its const parent from
    ``const_dir`` and the floors its sidecar recorded."""
    opt_reg = OptimRunRegistry(opt_dir)
    if opt_run_id not in opt_reg._index:
        raise KeyError(f"opt_run_id '{opt_run_id}' not in {opt_reg._index_path}. "
                       f"Known: {sorted(opt_reg.run_ids())}")
    sidecar = opt_reg.load_sidecar(opt_run_id)
    const_run_id = sidecar.get("parents", {}).get("upstream", {}).get("const_run_id")
    if not const_run_id:
        raise KeyError(f"opt run '{opt_run_id}' sidecar lacks "
                       "parents.upstream.const_run_id")
    const_run = ConstraintRunRegistry(const_dir).load(const_run_id)
    return OptRun(
        OptSolution.from_periods(opt_reg.load(opt_run_id), const_run), const_run,
        Conditioning.from_stage_config(sidecar.get("stage_config"), opt_run_id),
        opt_run_id=opt_run_id, sidecar=sidecar)
