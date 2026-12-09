"""
qp.py
=====
The neutral QP of Stage 4 and the contract of a QP backend (ADR 0042).

The Stage-4 orchestrator (:class:`pysuto.solver.Solver`) owns the model: per period it
builds one standard-form QP over ``x = [a; ε]`` and hands it to a **QP backend**, which
knows nothing of edges, rows, σ or periods. Nothing here imports a numerical solver.

.. math::

    \\min_x \\; \\tfrac12 x^\\top P x + q^\\top x
    \\quad\\text{s.t.}\\quad A_{eq}\\,x = b_{eq},\\;\\; A_{le}\\,x \\le b_{le}

Public API
----------
- :class:`QPProblem` — one period's standard-form QP
- :class:`QPResult` — what a backend returns
- :class:`QPBackend` — ``solve(problem, reuse, verbose)``, ``name``, ``settings``
- :data:`SOLVED`, :data:`SOLVED_INACCURATE`, :data:`FAILED` — the neutral statuses
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np
import scipy.sparse as sp

# Neutral status of a solve. The orchestrator accepts the first two and raises on
# FAILED, quoting the backend's raw status.
SOLVED             = "solved"
SOLVED_INACCURATE  = "solved_inaccurate"
FAILED             = "failed"


@dataclass
class QPProblem:
    """One period's QP over ``x = [a; ε]`` (``n_a`` flows, then ``n_eps`` slacks).

    Row order is the orchestrator's and a backend keeps it: soft rows (with their slack),
    hard equalities, then the ``≤`` rows.

    Parameters
    ----------
    P : scipy.sparse.spmatrix
        The quadratic cost, sparse and symmetric, ``n × n`` with ``n = n_a + n_eps``.
    q : numpy.ndarray
        The linear cost, length ``n``.
    A_eq : scipy.sparse.spmatrix
        The equality rows, sparse with ``n`` columns.
    b_eq : numpy.ndarray
        The right-hand side of the equality rows.
    A_le : scipy.sparse.spmatrix
        The ``≤`` rows, sparse with ``n`` columns.
    b_le : numpy.ndarray
        The right-hand side of the ``≤`` rows.
    n_a : int
        The number of flows.
    n_eps : int
        The number of slacks.
    feasibility_only : bool, default False
        Marks a probe, where only a yes/no answer is wanted and a backend may relax its
        tolerances.
    """
    P:      sp.spmatrix
    q:      np.ndarray
    A_eq:   sp.spmatrix
    b_eq:   np.ndarray
    A_le:   sp.spmatrix
    b_le:   np.ndarray
    n_a:    int
    n_eps:  int
    feasibility_only: bool = False

    @property
    def n(self) -> int:
        """The number of variables, ``n_a + n_eps``."""
        return self.n_a + self.n_eps


@dataclass
class QPResult:
    """A backend's answer to a :class:`QPProblem`.

    Parameters
    ----------
    x : numpy.ndarray
        The solution vector ``[a; ε]``.
    status : str
        The neutral status: ``solved``, ``solved_inaccurate`` or ``failed``.
    raw_status : str
        The backend's own status string.
    iterations : int
        The iterations of the solve.
    solve_time_s : float
        The time of the solve in seconds.
    objective : float
        The cost of the backend at ``x``.
    info : dict, optional
        Backend telemetry as JSON-safe scalars.
    iter_history : numpy.ndarray, optional
        Backend telemetry per iteration, a structured array whose dtype the backend owns.
    primal_residual : float, optional
        The final primal residual; None when the backend reports none.
    dual_residual : float, optional
        The final dual residual; None when the backend reports none.
    rel_gap : float, optional
        The final relative duality gap; None when the backend reports none.
    abs_gap : float, optional
        The final absolute duality gap; None when the backend reports none.
    reused : bool, default False
        True when the solve continued from the factorisation kept from the previous call
        (Clarabel's KKT-factorisation reuse, not the ``a_prior(t) = a*(t-1)`` prior).
    cold_restart : bool, default False
        True when a reused solve failed and a fresh instance solved the problem.
    """
    x:             np.ndarray
    status:        str
    raw_status:    str
    iterations:    int
    solve_time_s:  float
    objective:     float
    info:          Optional[dict]       = None
    iter_history:  Optional[np.ndarray] = None
    primal_residual: Optional[float]    = None
    dual_residual: Optional[float]      = None
    rel_gap:       Optional[float]      = None
    abs_gap:       Optional[float]      = None
    reused:        bool                 = False
    cold_restart:  bool                 = False


class QPBackend(Protocol):
    """The contract of a backend that solves a :class:`QPProblem`.

    ``name`` and ``settings`` (JSON-safe) are recorded in the opt sidecar. In ``solve``,
    ``reuse=True`` lets a backend continue from what it factorised on its previous call
    when the new problem has the same structure; ``reuse=False`` starts afresh. Reuse is
    for one caller at a time, never for concurrent calls. ``verbose`` asks for the
    backend's own log of the solve.

    Parameters
    ----------
    *args, **kwargs
        None: this is a protocol, and a backend defines its own constructor.

    Attributes
    ----------
    name : str
        The name of the backend.
    settings : dict
        The settings of the backend, JSON-safe.
    """

    name: str

    @property
    def settings(self) -> dict:
        """The settings of the backend, JSON-safe."""
        ...

    def solve(self, problem: QPProblem, reuse: bool = False,
              verbose: bool = False) -> QPResult:
        """Solve a QP.

        Parameters
        ----------
        problem : QPProblem
            The QP to solve.
        reuse : bool, default False
            Continue from the factorisation of the previous call when the structure
            matches; for one caller at a time.
        verbose : bool, default False
            Ask for the backend's own log of this solve.

        Returns
        -------
        QPResult
            The solution with its neutral and raw status.
        """
        ...
