"""
posterior.py
============
One year's posterior system of Stage 5.

:class:`PosteriorSystem` reduces a year at the QP's active set at ``a*`` (ADR
0044), factors the QR of the whitened system ``M = [G_k·diag(σ_a), diag(σ_c)]``
(``S = M Mᵀ``) once and serves the marginals (``κ``, ``σ_a*``), the covariance
of linear totals and the posterior draws off that one factorisation; ``S`` is
never formed. :mod:`pysuto.uncprop` validates the partition, loops over the
years and persists.

Public API
----------
- :class:`PeriodRows` — one year's row slices of a ConstraintRun and its opt result
- :class:`PosteriorSystem` — the year's active set, QR, ``κ``, aggregates, draws
- :class:`AggregateTerms` — one year's addends of K linear totals
- :func:`lower_bound_mask`, :func:`lower_bound_values` — the ADR 0039 bound
  extraction, shared with :mod:`pysuto.diag.stats.uncprop`
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.linalg import qr
from scipy.linalg.lapack import dpstrf

from .constraints.naming import SENSE_EQ, SENSE_LE


def lower_bound_mask(row_meta) -> np.ndarray:
    """Rows that are ADR 0039 lower bounds (read from ``type`` / ``variant``)."""
    if not {"type", "variant"} <= set(row_meta.columns):
        return np.zeros(len(row_meta), dtype=bool)
    is_lower = (row_meta["type"] == "bound") & (row_meta["variant"] == "lower")
    return is_lower.to_numpy()


def lower_bound_values(G_t: sp.csr_matrix, c_t: np.ndarray,
                       lower_bound: np.ndarray) -> np.ndarray:
    """Each column's lower-bound row ``l`` (NaN without one). An ADR 0039 row
    reads ``−a ≤ −l``: one nonzero, coefficient −1, so ``l = −c``."""
    bound_rows = np.flatnonzero(lower_bound)
    bound_cols = G_t[bound_rows].tocoo()             # one nonzero per bound row
    lower = np.full(G_t.shape[1], np.nan)
    lower[bound_cols.col] = -c_t[bound_rows[bound_cols.row]]   # −a ≤ −l
    return lower


@dataclass
class _PeriodReduction:
    """One period reduced at the QP's active set (:func:`_reduce_at_active_set`)."""
    keep:         np.ndarray            # bool (m_t,) — the rows of S_t
    bound_active: np.ndarray            # bool (n_t,) — lower bound binds: σ_a² → 0
    lower_bound:  np.ndarray            # (n_t,) — the bound row's l, NaN without one
    counts:       dict                  # JSON-safe diagnostics


@dataclass
class _WhitenedQR:
    """One period's ``Mᵀ = Q R`` (:func:`_whitened_qr`): ``Q``'s rows
    are ``Mᵀ``'s nonzero rows in ``order``, indices into its ``n_rows`` rows (the
    live edges, then one per soft row)."""
    Q:      np.ndarray
    order:  np.ndarray
    n_rows: int


@dataclass
class PeriodRows:
    """One year's row slices of a ConstraintRun and its opt result, each over the
    year's ``rows_t`` (``G`` over ``cols_t`` too)."""
    G:           sp.csr_matrix
    c:           np.ndarray             # rhs
    hard:        np.ndarray             # bool, σ_c = 0
    sense:       np.ndarray             # "eq" / "le"
    lower_bound: np.ndarray             # bool, ADR 0039 lower-bound rows
    left_out:    np.ndarray             # bool, scale-total ablation (all False else)
    residuals:   np.ndarray             # opt result: G·a* − c


@dataclass
class AggregateTerms:
    """One year's addends of K totals, over the totals ``nz`` it touches."""
    nz:        np.ndarray
    value:     np.ndarray               # W_tᵀ a*
    cov_prior: np.ndarray
    cov_post:  np.ndarray
    quad2:     np.ndarray               # (W∘W)ᵀ σ_a*²


class PosteriorSystem:
    """One year's posterior at the QP's active set at ``a*`` (ADR 0044).

    Built by :meth:`at_active_set`: the year is reduced to its kept rows and live
    (not bound-pinned) edges, and ``Mᵀ = Q R`` of the whitened system
    ``M = [G_k·diag(σ_a), diag(σ_c)]`` (``S = M Mᵀ``) is factored once. Then it
    serves the marginals (``kappa``, ``sigma_a_star``), :meth:`aggregate` and
    :meth:`draws` off that one QR; ``S`` is never formed.

    Attributes (all year-local, over the year's ``cols_t`` unless noted)
    ----------
    keep, bound_active, lower_bound, counts
        The reduction: kept rows (``m_t``), pinned edges, each edge's bound-row
        ``l`` (NaN without one) and the JSON-safe counts of the diagnostics.
    sigma_a2, live, kappa, var_post, sigma_a_star
        The prior variance, the live edges' indices, the contraction ``κ`` (zero
        off the live edges), ``σ²_a(1−κ)`` clipped at 0 and its square root.
    n_live
        The number of live edges.
    """

    def __init__(self, red: "_PeriodReduction", G_t: sp.csr_matrix,
                 sigma_a2: np.ndarray, sigma_c: np.ndarray) -> None:
        self.keep         = red.keep
        self.bound_active = red.bound_active
        self.lower_bound  = red.lower_bound
        self.counts       = red.counts
        self.sigma_a2     = sigma_a2
        sigma_a2_eff      = np.where(red.bound_active, 0.0, sigma_a2)
        self.live         = np.flatnonzero(sigma_a2_eff > 0.0)
        self.n_live       = int(self.live.size)
        self._sigma_live  = np.sqrt(sigma_a2_eff[self.live])

        G_k = G_t[red.keep]
        self.kappa = np.zeros(sigma_a2.size, dtype=np.float64)
        self._qr: Optional[_WhitenedQR] = None
        if G_k.shape[0] and self.live.size:
            self._qr = _whitened_qr(G_k[:, self.live], self._sigma_live,
                                    sigma_c[red.keep])
            self.kappa[self.live] = self._leverage()[:self.live.size]
        var_post = sigma_a2_eff * (1.0 - self.kappa)
        np.clip(var_post, 0.0, None, out=var_post)
        self.var_post     = var_post
        self.sigma_a_star = np.sqrt(var_post)

    @classmethod
    def at_active_set(
        cls,
        rows:         PeriodRows,
        sigma_a:      np.ndarray,
        sigma_c:      np.ndarray,
        *,
        bind_tol:     float,
        rank_tol:     float,
        force_pinned: Optional[np.ndarray] = None,
        force_free:   Optional[np.ndarray] = None,
    ) -> "PosteriorSystem":
        """The year's system from its rows, the conditioned ``σ_a`` (per column)
        and ``σ_c`` (per row; exact 0 on hard rows). ``force_pinned`` /
        ``force_free`` (per column) pin or free an edge whatever its bound's
        slack."""
        sigma_a2 = np.asarray(sigma_a, dtype=float) ** 2
        red = _reduce_at_active_set(rows, sigma_a2, bind_tol, rank_tol,
                                    force_pinned, force_free)
        return cls(red, rows.G.tocsr(), sigma_a2, np.asarray(sigma_c, dtype=float))

    def _leverage(self) -> np.ndarray:
        """The projector's diagonal over ``Mᵀ``'s rows; on the first n (the
        columns of ``G_k``) it is ``κ_i = σ²_{a,i} · g_iᵀ S⁻¹ g_i``, in [0, 1]."""
        fac = self._qr
        lev = np.zeros(fac.n_rows, dtype=np.float64)
        lev[fac.order] = np.einsum("ij,ij->i", fac.Q, fac.Q)
        return lev

    def _project(self, U: np.ndarray) -> np.ndarray:
        """``Qᵀv`` for each column ``u`` of ``U`` (n × K, over the live edges),
        padded to ``v = [u; 0]`` over the soft rows: ``‖Qᵀv‖² = (GΣw)ᵀS⁻¹(GΣw)``
        for ``u = diag(σ_a)·w``. No QR (no kept row) projects to nothing."""
        fac = self._qr
        if fac is None:
            return np.zeros((0, U.shape[1]))
        V = np.zeros((fac.order.size, U.shape[1]))
        on_edge = fac.order < U.shape[0]
        V[on_edge] = U[fac.order[on_edge]]
        return fac.Q.T @ V

    def aggregate(self, W_t: sp.csr_matrix, F_opt: np.ndarray) -> AggregateTerms:
        """The year's addends of the totals ``wᵀa*``: ``W_t`` is the year's
        ``cols_t`` rows of the aggregates' ``W`` (CSR). ``var(wᵀa*) = ‖u‖² −
        ‖Qᵀv‖²`` with ``u = diag(σ_a)·w`` on the live edges."""
        nz  = np.unique(W_t.indices)                  # the totals this year touches
        W_t = W_t[:, nz].toarray()
        U   = self._sigma_live[:, None] * W_t[self.live]
        P   = self._project(U)
        return AggregateTerms(
            nz        = nz,
            value     = W_t.T @ np.asarray(F_opt, dtype=float),
            cov_prior = W_t.T @ (self.sigma_a2[:, None] * W_t),
            cov_post  = U.T @ U - P.T @ P,
            quad2     = (W_t ** 2).T @ self.var_post,
        )

    def draws(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` posterior deviations ``diag(σ_a)·(I − QQᵀ)ξ`` over the year's
        edges, shape (n, n_t): one ``rng.standard_normal((n_rows, n))`` call,
        ``ξ ~ N(0, I)``. They satisfy every kept hard row and pin exactly."""
        n_rows = self.n_live if self._qr is None else self._qr.n_rows
        xi = rng.standard_normal((n_rows, n))
        if self._qr is not None:
            Q, order = self._qr.Q, self._qr.order
            xi[order] -= Q @ (Q.T @ xi[order])          # (I − QQᵀ)ξ
        d_t = np.zeros((xi.shape[1], self.kappa.size))
        d_t[:, self.live] = (self._sigma_live[:, None] * xi[:self.live.size]).T
        return d_t


def _reduce_at_active_set(rows: PeriodRows, sigma_a2_t: np.ndarray, bind_tol: float,
                          rank_tol: float, force_pinned: Optional[np.ndarray],
                          force_free: Optional[np.ndarray]) -> _PeriodReduction:
    """Reduce one period at the QP's active set at ``a*`` (ADR 0044).

    Kept rows: hard equalities, soft rows and binding bands, minus rows left
    without a live edge and hard rows linearly dependent on the others. A
    binding lower bound adds no row: it pins its edge (σ_a² → 0, σ_a* = 0).
    Rows flagged in ``left_out`` (the scale-total ablation; all ``False``
    otherwise) are dropped too; ``n_scale_totals_left_out`` counts those that
    would have been kept. ``force_pinned`` / ``force_free`` (per column)
    pin or free an edge whatever its bound's slack; ``n_forced_pinned`` /
    ``n_forced_free`` count the edges they move.
    """
    G_t, hard, sense = rows.G.tocsr(), rows.hard, rows.sense
    lower_bound      = rows.lower_bound
    nonneg  = hard & (sense == SENSE_LE)
    binding = nonneg & (rows.residuals >= -bind_tol)

    lower = lower_bound_values(G_t, rows.c, lower_bound)
    bound_active = np.zeros(G_t.shape[1], dtype=bool)
    bound_active[G_t[np.flatnonzero(binding & lower_bound)].tocoo().col] = True
    n_pinned = n_freed = 0
    if force_pinned is not None:
        n_pinned = int((force_pinned & ~bound_active).sum())
        bound_active |= force_pinned
    if force_free is not None:
        n_freed = int((force_free & bound_active).sum())
        bound_active &= ~force_free
    live = ~bound_active & (sigma_a2_t > 0.0)

    keep = (hard & (sense == SENSE_EQ)) | ~hard | (binding & ~lower_bound)
    keep &= np.asarray(abs(G_t) @ live.astype(float)).ravel() > 0.0
    n_left_out = int((keep & rows.left_out).sum())
    keep &= ~rows.left_out
    dependent = _dependent_hard_rows(G_t, live, np.flatnonzero(keep & hard), rank_tol)
    keep[dependent] = False

    return _PeriodReduction(
        keep         = keep,
        bound_active = bound_active,
        lower_bound  = lower,
        counts       = {
            "n_bound_active":          int(bound_active.sum()),
            "n_bands_binding":         int((binding & ~lower_bound).sum()),
            "n_hard_dependent":        int(dependent.size),
            "n_rows_kept":             int(keep.sum()),
            "n_scale_totals_left_out": n_left_out,
            "n_forced_pinned":         n_pinned,
            "n_forced_free":           n_freed,
        },
    )


def _dependent_hard_rows(G_t: sp.csr_matrix, live: np.ndarray, hard_rows: np.ndarray,
                         rank_tol: float) -> np.ndarray:
    """Hard rows linearly dependent on the others over the live edges (closed
    balance loops, a band's two rows at 0 = 0): the rows past the numerical
    rank of a pivoted Cholesky of the unit-diagonal Gram ``G_h·G_hᵀ``.

    The Gram is unweighted on purpose: weighted by σ_a², rows that differ
    only on low-σ edges look parallel and an exact pin would be lost. The
    dense Gram is m_h² floats (≈ 280 MB for copper's ≈ 5,900 hard rows).
    Dropping the dependent rows keeps ``S_t`` non-singular with every kept
    hard row at exactly zero σ_c."""
    if hard_rows.size < 2:
        return np.zeros(0, dtype=np.int64)
    G_h  = G_t[hard_rows][:, np.flatnonzero(live)]
    gram = (G_h @ G_h.T).toarray()
    scale = 1.0 / np.sqrt(np.diag(gram))
    _, piv, rank, info = dpstrf(gram * scale[:, None] * scale[None, :],
                                lower=1, tol=rank_tol)
    if info < 0:
        raise ValueError(f"dpstrf: argument {-info} is invalid")
    return np.sort(hard_rows[piv[rank:] - 1])


def _whitened_qr(G_k: sp.csr_matrix, sigma_a: np.ndarray,
                 sigma_c: np.ndarray) -> _WhitenedQR:
    """The QR of the whitened system ``Mᵀ = Q R``, with
    ``M = [G_k · diag(σ_a), diag(σ_c)]`` so that ``S = M Mᵀ``.

    ``Mᵀ``'s ``n_rows`` rows are the n columns of ``G_k`` followed by one row
    per soft constraint row (σ_c > 0; hard rows add none). Householder QR of
    its nonzero rows sorted by decreasing norm (``order``, indices into those
    ``n_rows``) keeps the projector ``QQᵀ`` onto ``M``'s row space exact to
    rounding; an LU of ``S`` does not, because forming ``S`` squares ``M``'s
    condition number. Rows of edges in no kept row are left out of
    ``order``: their projector rows are zero.
    """
    m, n = G_k.shape
    soft = np.flatnonzero(sigma_c > 0.0)
    Mt = sp.vstack([
        (G_k @ sp.diags(sigma_a)).T,
        sp.csr_matrix((sigma_c[soft], (np.arange(soft.size), soft)),
                      shape=(soft.size, m)),
    ]).tocsr()
    row_norm = np.sqrt(np.asarray(Mt.multiply(Mt).sum(axis=1)).ravel())
    order    = np.argsort(-row_norm, kind="stable")
    order    = order[row_norm[order] > 0.0]
    if order.size < m:
        # A full-row-rank M has ≥ m nonzero rows; an economic Q of a wide
        # Mᵀ is square and would report κ = 1 on every edge.
        raise ValueError(f"_whitened_qr: Mᵀ has {order.size} nonzero rows for {m} "
                         f"kept constraint rows — the kept rows are dependent")
    Q, _ = qr(Mt[order].toarray(order="F"), mode="economic", overwrite_a=True,
              check_finite=False)
    return _WhitenedQR(Q=Q, order=order, n_rows=n + soft.size)
