"""optrun.py
=========
One opt run as the diagnostics read it: its year-local periods, the complete solution
assembled from them, the ``ConstraintRun`` it solved and the σ conditioning it used.

:func:`load_opt_run` follows an opt run's sidecar to its const parent and recorded
conditioning once; :meth:`OptRun.from_results` does the same for the live results of
``Solver.solve_all``. :class:`OptSolution` scatters every period's ``F_opt`` over its
``cols_t`` and its ``residuals`` / ``c_star`` over its ``rows_t`` into one ``(E,)`` and
two ``(M,)`` vectors; each edge and row belongs to exactly one period, so they carry no
placeholder (ADR 0042).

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

    Parameters
    ----------
    periods : dict
        Period label to ``OptimResult``: ``F_opt`` over ``cols_t``, ``residuals`` and
        ``c_star`` over ``rows_t``, the period's ``a_prior`` and its telemetry.
    F : numpy.ndarray
        The flows of every period over the whole run, shape ``(E,)``.
    c_star : numpy.ndarray
        ``c + ε`` over the whole run, shape ``(M,)``.
    residuals : numpy.ndarray
        ``G·F − c`` over the whole run, shape ``(M,)``.
    """
    periods:   "Dict[str, OptimResult]"
    F:         np.ndarray
    c_star:    np.ndarray
    residuals: np.ndarray

    @classmethod
    def from_periods(cls, periods: "Dict[str, OptimResult]",
                     constraint_run: "ConstraintRun") -> "OptSolution":
        """Scatter the periods into one ``F``, ``c_star`` and ``residuals``.

        Parameters
        ----------
        periods : dict
            Period label to ``OptimResult``.
        constraint_run : ConstraintRun
            The run the periods solved; it gives the sizes ``(M, E)`` of ``G``.

        Returns
        -------
        OptSolution
            The assembled solution.
        """
        n_rows, n_edges = constraint_run.G.shape
        F         = np.zeros(n_edges)
        c_star    = np.zeros(n_rows)
        residuals = np.zeros(n_rows)
        for t, r in periods.items():
            F[r.cols_t]         = r.F_opt
            residuals[r.rows_t] = r.residuals
            c_star[r.rows_t]    = r.c_star
        return cls(periods=dict(periods), F=F, c_star=c_star, residuals=residuals)


@dataclass(frozen=True)
class OptRun:
    """An opt run with what a diagnostic needs of it.

    Parameters
    ----------
    solution : OptSolution
        The solution of every period.
    const_run : ConstraintRun
        The constraint run that was solved.
    conditioning : ``Conditioning``
        The σ floors the solve used.
    opt_run_id : str, optional
        The run id; None for a live run that is not persisted.
    sidecar : dict, optional
        The run's sidecar; None for a live run that is not persisted.
    """
    solution:     OptSolution
    const_run:    "ConstraintRun"
    conditioning: Conditioning
    opt_run_id:   Optional[str] = None
    sidecar:      Optional[dict] = None

    @classmethod
    def from_results(cls, results: "Dict[str, OptimResult]",
                     const_run: "ConstraintRun",
                     conditioning: Optional[Conditioning] = None) -> "OptRun":
        """Build a live run from the results of ``Solver.solve_all``.

        Parameters
        ----------
        results : dict
            Period label to ``OptimResult``.
        const_run : ConstraintRun
            The constraint run the solver consumed.
        conditioning : ``Conditioning``, optional
            The σ floors the solve used; None takes the library defaults.

        Returns
        -------
        OptRun
            A run without ``opt_run_id`` and ``sidecar``.
        """
        return cls(OptSolution.from_periods(results, const_run), const_run,
                   conditioning if conditioning is not None else Conditioning())


def load_opt_run(opt_run_id: str, *, opt_dir: str, const_dir: str) -> OptRun:
    """Load an opt run with its const parent and the σ floors its sidecar recorded.

    Parameters
    ----------
    opt_run_id : str
        The opt run to load.
    opt_dir : str
        The opt run store.
    const_dir : str
        The const run store that holds the parent.

    Returns
    -------
    OptRun
        The persisted run.

    Raises
    ------
    KeyError
        If the run is not in ``opt_dir``, or its sidecar names no const parent.
    """
    opt_reg = OptimRunRegistry(opt_dir)
    if opt_run_id not in opt_reg:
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
