"""
period.py
=========
One period's rows, σ conditioning and QP, held in one place (ADR 0042).

:class:`PeriodQP` selects a period's rows and edges of a
:class:`pysuto.constraints.ConstraintRun` once, conditions σ once (through
:class:`pysuto._conditioning.Conditioning`) and serves everything the orchestrator
needs of that period: the neutral QP (:meth:`PeriodQP.formulate`, read back through
:meth:`PeriodProblem.read_back`), the feasibility probe QP (:meth:`PeriodQP.probe`) and
the objective score of a posterior (:meth:`PeriodQP.score`). This module imports no
numerical solver and no backend.

Row layout (solver-neutral, :func:`row_layout`): ``row_meta`` carries only ``sense`` and
``is_hard``, and a period's QP rows are, in this order,

* soft equalities ``G a − ε = c`` — one slack ``ε`` each, a free decision variable;
* hard equalities (mass balance);
* hard ``≤`` rows (ratio bounds and flow lower bounds, ADR 0039; the upper bounds and
  the bound ``l = u = 0`` of a no-data edge reach only the feasibility probe).

Public API
----------
- :func:`row_layout` — ``(sense, is_hard)`` → row permutation / slack count / group sizes
- :func:`free_rows` — the soft rows: equalities that are not hard
- :class:`PeriodQP` — a period's rows and σ; ``formulate``, ``probe``, ``score``
- :class:`PeriodProblem`, :class:`PeriodSolution` — a formulated QP and its read-back
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Optional

import numpy as np
import scipy.sparse as sp

from ._conditioning import Conditioning
from .constraints import ConstraintRun
from .constraints.naming import SENSE_EQ, SENSE_LE, TYPE_RATIO, TYPE_SUM
from .qp import QPProblem

# Diagonal of the feasibility probe's P (not the slack ε of the QP).
_PROBE_DIAG = 1e-10

QP_VARIABLES = ("flows", "defects")


# ============================================================================
# Row realisation: (sense, is_hard) → how the QP carries the row
# ============================================================================
# Which of the three row groups a row belongs to. Groups are laid out in this order
# in the QP; a soft equality carries one slack column (``Gx - ε = c``).
GROUP_SOFT_EQ = 0
GROUP_HARD_EQ = 1
GROUP_LE      = 2
_N_GROUPS     = 3

# Total over {sense} × {is_hard}. ``None`` is a named gap, not a default.
_ROW_GROUP = {
    (SENSE_EQ, False): GROUP_SOFT_EQ,
    (SENSE_EQ, True):  GROUP_HARD_EQ,
    (SENSE_LE, True):  GROUP_LE,
    (SENSE_LE, False): None,
}


@dataclass(frozen=True)
class RowLayout:
    """Solver-neutral layout of one set of rows: ``perm`` maps the QP row order
    ``[soft eq; hard eq; le]`` to original row positions; ``n_slack`` (= soft
    equalities), ``n_eq`` (hard equalities) and ``n_le`` (``≤`` rows) are the group
    sizes."""
    perm:    np.ndarray
    n_slack: int
    n_eq:    int
    n_le:    int


def row_layout(sense, is_hard) -> RowLayout:
    """Realise per-row ``sense`` and ``is_hard`` arrays as a ``RowLayout``.

    Parameters
    ----------
    sense : array-like of str
        The sense of each row, ``SENSE_EQ`` or ``SENSE_LE``.
    is_hard : array-like of bool
        Whether each row is hard.

    Returns
    -------
    ``RowLayout``
        The row permutation and the group sizes.

    Raises
    ------
    NotImplementedError
        If a row is a soft ``le`` row (no builder emits one).
    ValueError
        If a ``sense`` is unknown.
    """
    sense   = np.asarray(sense)
    is_hard = np.asarray(is_hard).astype(bool)
    group   = np.full(sense.size, -1, dtype=np.int64)
    for (s, hard), g in _ROW_GROUP.items():
        mask = (sense == s) & (is_hard == hard)
        if not mask.any():
            continue
        if g is None:
            raise NotImplementedError(
                f"{int(mask.sum())} row(s) with sense={s!r}, is_hard={hard}: a soft "
                f"inequality has no realisation in the QP (no builder emits one)"
            )
        group[mask] = g
    if (group < 0).any():
        raise ValueError(
            f"unknown row sense(s) {sorted(set(sense[group < 0].astype(str)))}; "
            f"expected {SENSE_EQ!r} or {SENSE_LE!r}"
        )
    idx = [np.flatnonzero(group == g) for g in range(_N_GROUPS)]
    return RowLayout(
        perm    = np.concatenate(idx),
        n_slack = idx[GROUP_SOFT_EQ].size,
        n_eq    = idx[GROUP_HARD_EQ].size,
        n_le    = idx[GROUP_LE].size,
    )


def free_rows(sense, is_hard) -> np.ndarray:
    """Return the mask of the soft rows.

    A soft row is an equality that is not hard: it has a slack ε and a σ_c in the
    objective. :func:`row_layout` refuses any other non-hard row.

    Parameters
    ----------
    sense : array-like of str
        The sense of each row.
    is_hard : array-like of bool
        Whether each row is hard.

    Returns
    -------
    numpy.ndarray
        Boolean mask over the rows.
    """
    return (np.asarray(sense) == SENSE_EQ) & ~np.asarray(is_hard).astype(bool)


# ============================================================================
# The formulated QP and its read-back
# ============================================================================

@dataclass(frozen=True)
class PeriodSolution:
    """A period's answer in the orchestrator's terms, all year-local.

    Parameters
    ----------
    F : numpy.ndarray
        The flows over the period's edges.
    eps : numpy.ndarray
        The slack ε of each soft row, in QP row order.
    c_star : numpy.ndarray
        ``c + ε`` over the period's rows, in original row order.
    residuals : numpy.ndarray
        ``G·F − c`` over the period's rows, in original row order.
    objective : float
        The objective in the flows convention, ``J − Σ(a_prior/σ_a)²``, whichever
        ``qp_variables`` solved.
    """
    F:         np.ndarray
    eps:       np.ndarray
    c_star:    np.ndarray
    residuals: np.ndarray
    objective: float


@dataclass(frozen=True)
class PeriodProblem:
    """One period's neutral QP for one prior, and what reads its answer back.

    Parameters
    ----------
    qp : QPProblem
        The solver-neutral QP.
    a_prior : numpy.ndarray
        The prior mean over the period's edges.
    period : PeriodQP
        The period that formulated the QP.
    a_shift : numpy.ndarray
        What the backend's variables ``x = [a − a_shift; ε]`` are measured from: 0 for
        ``flows``, ``a_prior`` for ``defects``.
    objective_offset : float
        The constant that moves the backend's cost back to the flows convention.
    """
    qp:               QPProblem
    a_prior:          np.ndarray
    period:           PeriodQP
    a_shift:          np.ndarray
    objective_offset: float

    def read_back(self, x: np.ndarray, objective: float) -> PeriodSolution:
        """Turn the backend's answer into period-local arrays.

        Parameters
        ----------
        x : numpy.ndarray
            The backend's solution vector ``[a − a_shift; ε]``.
        objective : float
            The backend's cost.

        Returns
        -------
        PeriodSolution
            The flows, slacks, residuals and objective of the period.
        """
        p = self.period
        n_a, n_slack = self.qp.n_a, self.qp.n_eps
        F   = self.a_shift + x[:n_a]
        eps = x[n_a:] if n_slack else np.zeros(0)
        # ε back into row order on the period's row block
        eps_full = np.zeros(p.G.shape[0])
        if n_slack:
            eps_full[p.layout.perm[:n_slack]] = eps
        return PeriodSolution(
            F         = F,
            eps       = eps,
            c_star    = p.c + eps_full,
            residuals = np.asarray(p.G @ F - p.c),
            objective = float(objective) - self.objective_offset,
        )


# ============================================================================
# PeriodQP
# ============================================================================

class PeriodQP:
    """The rows, edges and QP of one period of a constraint run.

    The rows and edges are selected once and σ is conditioned once.

    Parameters
    ----------
    run : ConstraintRun
        A block-path :class:`~pysuto.constraints.ConstraintRun` (``G_blocks`` set).
    label : str
        The period's label, a key of ``run.edge_cols_by_t``.
    conditioning : ``Conditioning``
        The σ floors; they condition σ_a here and σ_c of the soft rows on first use.
    prior : tuple, optional
        ``conditioning.prior_of(run)``, when the caller has conditioned it once for every
        period (the ceiling is a global maximum). None conditions it here.
    qp_variables : {"flows", "defects"}, default "flows"
        ``"flows"`` solves for ``a``; ``"defects"`` solves for ``d = a − a_prior``
        (same P and A, ``q = 0``, ``b = c − G·a_prior``).

    Attributes
    ----------
    cols : numpy.ndarray
        The global edge columns of the period.
    rows : numpy.ndarray
        The global constraint rows of the period.
    G : scipy.sparse.csr_matrix
        The period's block over ``rows`` × ``cols``.
    c : numpy.ndarray
        The right-hand side over ``rows``.
    sigma_a : numpy.ndarray
        The conditioned σ_a over ``cols``.
    a_seed : numpy.ndarray
        The conditioned cold prior mean ``f_agg`` over ``cols``.
    layout : ``RowLayout``
        The layout of ``rows``; it refuses a soft ``≤`` row on use.

    Notes
    -----
    The attributes are year-local and read-only.
    """

    def __init__(
        self,
        run:          ConstraintRun,
        label:        str,
        conditioning: Conditioning,
        *,
        prior:        Optional[tuple] = None,
        qp_variables: str = "flows",
    ) -> None:
        if qp_variables not in QP_VARIABLES:
            raise ValueError(
                f"qp_variables must be 'flows' or 'defects', got {qp_variables!r}")
        self.label        = label
        self.qp_variables = qp_variables
        self._conditioning = conditioning
        self._run          = run
        a_0, sigma_a = (conditioning.prior_of(run)
                        if prior is None else prior)
        self.cols     = run.edge_cols_by_t[label]
        self.rows     = np.where(run.row_meta["time"].astype(str).to_numpy() == label)[0]
        self.row_meta = run.row_meta.iloc[self.rows]
        self.G        = run.G_blocks[label].tocsr()
        data          = run.timestep_data[label]
        self.c        = np.asarray(data["c"], dtype=float)[self.rows]
        self._sigma_c_raw = np.asarray(data["sigma_c"], dtype=float)[self.rows]
        self.sigma_a  = sigma_a[self.cols]
        self.a_seed   = a_0[self.cols]
        self._inv_sa  = 1.0 / (self.sigma_a ** 2)

    @cached_property
    def layout(self) -> RowLayout:
        """The row layout of this period: its rows ordered by sense and hardness.

        Returns
        -------
        ``RowLayout``
            The row permutation and the group sizes, from ``row_meta``'s ``sense``
            and ``is_hard`` columns.
        """
        return row_layout(self.row_meta["sense"].to_numpy(),
                          self.row_meta["is_hard"].to_numpy())

    @cached_property
    def _hard(self) -> np.ndarray:
        return self.row_meta["is_hard"].to_numpy().astype(bool)

    @cached_property
    def _free(self) -> np.ndarray:
        return free_rows(self.row_meta["sense"].to_numpy(), self._hard)

    @cached_property
    def _sigma_c(self) -> np.ndarray:
        """σ_c over the rows, conditioned on the soft ones (1.0 on the others)."""
        return self._conditioning.soft_sigma_c(self._sigma_c_raw, self._free, self.label)

    # ------------------------------------------------------------------
    # The QP
    # ------------------------------------------------------------------

    def formulate(self, a_prior: Optional[np.ndarray] = None) -> PeriodProblem:
        """Formulate the period's neutral QP over ``x = [a − a_shift; ε]``.

        Parameters
        ----------
        a_prior : numpy.ndarray, optional
            The prior mean over ``cols``; None takes the cold seed ``a_seed``.

        Returns
        -------
        PeriodProblem
            The QP with what reads its answer back.
        """
        a_prior_t = self.a_seed.copy() if a_prior is None else a_prior
        layout    = self.layout
        perm      = layout.perm
        n_slack, n_eq, n_le = layout.n_slack, layout.n_eq, layout.n_le
        n_a, m_t  = self.G.shape[1], self.G.shape[0]
        inv_sa_t  = self._inv_sa

        G_p   = self.G[perm]
        S_top = -sp.eye(n_slack, format="csr") if n_slack else sp.csr_matrix((0, 0))
        S_bot = sp.csr_matrix((n_eq + n_le, n_slack))
        S     = sp.vstack([S_top, S_bot], format="csr") if n_slack else \
                sp.csr_matrix((m_t, 0))
        A     = sp.hstack([G_p, S], format="csr")
        b     = self.c[perm]

        if n_slack:
            inv_scf = 1.0 / (self._sigma_c[perm[:n_slack]] ** 2)
        else:
            inv_scf = np.zeros(0)
        # P is built CSC here, where the diagonal is assembled; the backend converts it
        # to the triangle its solver wants.
        P = sp.diags(2.0 * np.concatenate([inv_sa_t, inv_scf]), format="csc")
        # Prior offset: the backend solves for x = a − a_shift. "flows": a_shift = 0;
        # "defects": a_shift = a_prior, so q = 0 and the backend's cost is J itself rather
        # than J − Σ(a_prior/σ_a)², a constant that dwarfs J on copper and costs the
        # solver its relative gap. objective_offset moves the reported objective back to
        # the flows convention.
        a_shift = a_prior_t if self.qp_variables == "defects" else np.zeros(n_a)
        q       = np.concatenate([-2.0 * inv_sa_t * (a_prior_t - a_shift),
                                  np.zeros(n_slack)])
        b       = b - G_p @ a_shift
        objective_offset = float(inv_sa_t @ (a_shift * (2.0 * a_prior_t - a_shift)))

        n_top = n_slack + n_eq
        qp = QPProblem(
            P = P, q = q,
            A_eq = A[:n_top], b_eq = b[:n_top],
            A_le = A[n_top:], b_le = b[n_top:],
            n_a = n_a, n_eps = n_slack,
        )
        return PeriodProblem(qp, a_prior_t, self, a_shift, objective_offset)

    # ------------------------------------------------------------------
    # Feasibility probe
    # ------------------------------------------------------------------

    def probe(self) -> QPProblem:
        """Return the feasibility-only QP of the period.

        The objective is ``½·1e-10·‖a‖²`` (``P = 1e-10·I``, ``q = 0``). The constraints
        are the period's hard rows and its edges' flow bounds ``a ≤ u``, ``−a ≤ −l``.
        The probe-only bounds are part of ``u`` and ``l``: the prior box and ``l = u = 0``
        on a no-data edge. The tiny diagonal keeps P strictly positive definite for the
        backend and does not affect feasibility detection.

        Returns
        -------
        QPProblem
            The QP, with ``feasibility_only`` set.
        """
        layout = self.layout
        n_a    = self.G.shape[1]
        idx_eq = layout.perm[layout.n_slack:layout.n_slack + layout.n_eq]
        idx_le = layout.perm[layout.n_slack + layout.n_eq:]
        identity = sp.eye(n_a, format="csr")
        return QPProblem(
            P     = sp.diags(np.full(n_a, _PROBE_DIAG), format="csc"),
            q     = np.zeros(n_a),
            A_eq  = self.G[idx_eq],
            b_eq  = self.c[idx_eq],
            A_le  = sp.vstack([self.G[idx_le], identity, -identity], format="csr"),
            b_le  = np.concatenate([self.c[idx_le], self._run.u[self.cols],
                                    -self._run.l[self.cols]]),
            n_a   = n_a,
            n_eps = 0,
            feasibility_only = True,
        )

    def explain_infeasible(self, x) -> str:
        """Name the hard rows with the largest ``|G·a − c|`` at a probe point.

        The result is a hint, not the conflicting set.

        Parameters
        ----------
        x : array-like
            The point that the probe returned.

        Returns
        -------
        str
            The five worst rows with their constraint id and residual, or a note that no
            diagnostic is available.
        """
        try:
            x = np.asarray(x)
            n_a = self.G.shape[1]
            if x.size >= n_a:
                resid = self.G @ x[:n_a] - self.c
                hard_resid = np.where(self._hard, np.abs(resid), 0.0)
                worst = np.argsort(-hard_resid)[:5]
                return "; ".join(
                    f"row={int(i)} cid={self.row_meta.iloc[int(i)]['constraint_id']!r} "
                    f"|residual|={hard_resid[i]:.3e}"
                    for i in worst
                )
            return "(no diagnostic — solution vector unavailable)"
        except Exception as e:                              # pragma: no cover
            return f"(diagnostic failed: {e})"

    # ------------------------------------------------------------------
    # Objective score
    # ------------------------------------------------------------------

    def score(self, F: np.ndarray, a_prior: Optional[np.ndarray] = None) -> dict:
        """Score a year-local posterior under this period's QP.

        ``total`` is ``J = Σ((F − a_prior)/σ_a)² + Σ_free((G·F − c)/σ_c)²``: the cost of
        the defects form, and the ``objective`` of the flows form plus
        ``Σ(a_prior/σ_a)²``.
        A posterior from a QP with other hard rows can breach the hard rows of this
        period; ``J`` is then not a comparison at a feasible point.

        Parameters
        ----------
        F : numpy.ndarray
            The posterior flows over ``cols``.
        a_prior : numpy.ndarray, optional
            The prior mean over ``cols``; None takes the cold seed ``a_seed``.

        Returns
        -------
        dict
            ``total`` and its parts: ``edges`` (the defects), ``sum_rows`` (free
            ``type == "sum"`` rows), ``soft_ratios`` (free ``type == "ratio"`` rows) and
            ``other_soft`` (any other free row). ``max_hard_violation`` (kt) is the
            largest breach of a hard row: ``|G·F − c|`` on an equality row,
            ``max(0, G·F − c)`` on a ``le`` row.

        Raises
        ------
        ValueError
            If ``F`` does not have one value per edge of the period.
        """
        F = np.asarray(F, dtype=float)
        if F.shape != self.cols.shape:
            raise ValueError(
                f"period {self.label!r} has {self.cols.size} edges, "
                f"F has shape {F.shape}")
        prior = self.a_seed if a_prior is None else np.asarray(a_prior, dtype=float)
        edges = float((((F - prior) / self.sigma_a) ** 2).sum())

        sense = self.row_meta["sense"].to_numpy()
        hard  = self._hard
        free  = self._free
        typ   = self.row_meta["type"].astype(str).to_numpy()
        resid = self.G @ F - self.c
        zsq   = np.where(free, (resid / self._sigma_c) ** 2, 0.0)
        breach = np.concatenate([
            np.abs(resid[hard & (sense == SENSE_EQ)]),
            np.maximum(resid[hard & (sense == SENSE_LE)], 0.0), [0.0]])
        out = {
            "edges":       edges,
            "sum_rows":    float(zsq[free & (typ == TYPE_SUM)].sum()),
            "soft_ratios": float(zsq[free & (typ == TYPE_RATIO)].sum()),
            "other_soft":  float(
                zsq[free & (typ != TYPE_SUM) & (typ != TYPE_RATIO)].sum()),
        }
        out["total"] = edges + out["sum_rows"] + out["soft_ratios"] + out["other_soft"]
        out["max_hard_violation"] = float(breach.max())
        return out
