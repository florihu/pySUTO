"""
uncprop.py
==========
Stage 5 — Posterior uncertainty propagation.

Loads a persisted Stage-4 :class:`OptimResult` set plus its upstream
:class:`ConstraintRun`, then computes the marginal posterior standard
deviation σ_{a*}(t) and the (1-α) Gaussian confidence interval for every
edge × timestep, using the closed-form GLS expression

    σ²_{a*,i}(t) = σ²_{a,i} · (1 - σ²_{a,i} · ‖L(t)⁻¹ g_i‖²)

with ``S(t) = G · diag(σ²_a) · Gᵀ + diag(σ²_c(t)) = L(t) · L(t)ᵀ`` and
``g_i = col_i(G)``.

Stage 5 runs on the per-year block path only (a const run without ``G_blocks``
raises), where ``S(t)`` is never formed: ``σ²_{a,i} · g_iᵀ S⁻¹ g_i`` is the leverage of edge i in the whitened
system ``M = [G_t · diag(σ_a), diag(σ_c)]`` (``S = M Mᵀ``), read off a dense QR
of ``Mᵀ`` (:class:`PosteriorSystem`), so it lies in [0, 1]. Forming
``S`` squares ``M``'s condition number; with σ_a spanning 1e-8 … 1e6 kt on
copper, an LU of ``S`` put the contraction outside [0, 1] on 331 edges of 1995
and 368 of 2016 in ``uncprop_20261014_140949_fcf53674`` (#27).

σ_a and a₀ are pulled through :func:`_conditioning.condition_prior`
with the same floor / ceiling rules the solver applied, so the posterior
is mathematically consistent with the ``a*`` the solver returned.
σ_c on hard rows is forced to exact zero; soft rows receive a numerical
floor only.

The posterior is the QP's linearisation at its active set at ``a*`` (#27, ADR
0044), so it depends on ``a*`` through which rows and pins enter ``S(t)``: a hard inequality row (``sense == "le"``) enters ``S(t)`` only where it
binds at ``a*`` (``G·a* − c ≥ −bind_tol``); a binding ADR 0039 lower bound
pins its edge (``σ_a² → 0``, ``σ_a* = 0``) instead of adding a row; a binding
band is an equality; slack rows drop out. Rows left without a live edge and
hard rows linearly dependent on the others (pivoted Cholesky of the scaled
hard block, ``rank_tol``) are dropped, so ``S(t)`` stays non-singular with
hard rows at exactly zero σ_c. Intervals clip at the structural zero only
(edges with a lower-bound row); ``l`` / ``u`` of the ConstraintRun carry the
prior box and the zero pin, which never reached the QP.

``exclude_scale_totals`` (#87, default off) leaves the scale totals and scrap
level anchors (:data:`SCALE_TOTAL_VARIANTS`) out of ``S(t)``: an ablation that
measures how much of the contraction comes from the model's own Σ f_agg totals,
whose information the prior already carries. ``a*`` is untouched.

Aggregates (#81, in memory only). The marginals do not give the σ
of a total ``wᵀa*``: the constraints correlate the edges, so adding their σ_a*
in quadrature misstates it. With ``u = diag(σ_a)·w`` on the live edges and
``v = [u; 0]`` padded over ``Mᵀ``'s soft rows, ``var(wᵀa*) = wᵀΣ_a w −
(GΣ_a w)ᵀ S⁻¹ (GΣ_a w) = ‖u‖² − ‖Qᵀv‖²``, read off the same QR as κ.
``compute(..., aggregates=AggregateSpec)`` returns the K×K prior and posterior
covariance of K such totals; the years are separate QPs, so their contributions
add and totals of different years never covary. ``draws`` returns posterior
deviations ``diag(σ_a)·(I − QQᵀ)ξ`` (edge part, ξ ~ N(0, I) from the caller's
generator): they satisfy every kept hard row and pin exactly, and a smooth
function of a* gets its delta-method σ from them by finite differences.
``force_pinned`` / ``force_free`` override the slack rule edge by edge, for the
degenerate bounds #99 found sitting at ``bind_tol``.

Derivation and decisions: ADR 0044.

Opt runs solved with ``prior_mode="warm"`` chain the years (``a_prior(t) =
a*(t−1)``), which this stage does not model: it linearises each year at its own
``a*`` with the prior fixed and adds the years without covariance, so on a warm
run the posterior is conditional on the previous year's optimum. :meth:`KalmanUncProp.compute`
logs a warning on such a run and the sidecar records ``prior_mode``.

Public API
----------
- :class:`BaseUncProp` — ABC with single :meth:`compute` method (an extension
  sketch: the one concrete adds keyword-only arguments)
- :class:`KalmanUncProp` — closed-form GLS concrete subclass
- :class:`PosteriorSystem` / :class:`PeriodRows` — one year at the active set:
  reduction, QR, κ, aggregates and draws
- :class:`UncPropResult` / :class:`UncPropTimestep` — return dataclasses
- :class:`AggregateSpec` / :class:`AggregateMoments` — K linear totals of the
  edges and their posterior covariance (#81)
- :func:`z_alpha`, :func:`lower_bound_mask`, :func:`lower_bound_values` — the
  interval half-width factor and the ADR 0039 bound extraction, shared with
  :mod:`pysuto.diag.stats.uncprop`
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Mapping, Optional

import numpy as np
import scipy.sparse as sp
from scipy.linalg import qr
from scipy.linalg.lapack import dpstrf
from scipy.stats import norm

from ._conditioning import (
    DEFAULT_CONDITIONING, condition_prior, condition_sigma_c, recorded_conditioning,
)
from .constraints.naming import SENSE_EQ, SENSE_LE
from .logging import get_logger
from .registry import ConstraintRunRegistry, OptimRunRegistry, UncPropRunRegistry
from .registry.optim import warn_if_prefix_block_run

logger = get_logger("pysuto.uncprop")


# Active set (#27). A hard inequality row binds when G·a* − c ≥ −bind_tol (kt,
# 1 kg). Clarabel's a* has no clean gap there (thousands of bound edges sit in
# [1e-7, 1e-6) kt), so a measure reports the pinned set's sensitivity to it.
# rank_tol is the pivot tolerance of the unit-diagonal Gram of the hard rows.
DEFAULT_BIND_TOL               = 1e-6
DEFAULT_RANK_TOL               = 1e-10

# Scale-total ablation (#87). Sum rows whose c is the model's own Σ f_agg: the
# supply / use total-output scale totals (ADR 0006) and the ICSG scrap level
# anchors (ADR 0031), read from row_meta ``type`` / ``variant``. Their prior
# information is already in σ_a, so ``exclude_scale_totals`` leaves them out of
# S(t) to measure how much of the contraction they add.
DEFAULT_EXCLUDE_SCALE_TOTALS   = False
SCALE_TOTAL_VARIANTS           = ("supplytotout", "usetotout", "smelterscrap",
                                  "directrefscrap")

# Checks that log, never gate: κ is a leverage, in [0, 1] up to rounding, and the
# hard equalities hold at a* to the solver's tolerance (README Stage 5).
KAPPA_WARN_ABOVE               = 1.0 + 1e-6
HARD_RESID_WARN_ABOVE          = 1e-6


def z_alpha(alpha: float) -> float:
    """Half-width factor ``z = Φ⁻¹(1 − α/2)`` of the (1−α) Gaussian interval."""
    return float(norm.ppf(1.0 - alpha / 2.0))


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


# =============================================================================
# Return dataclasses
# =============================================================================

@dataclass
class UncPropTimestep:
    """Per-timestep posterior summary.

    Year-local: sigma_a_star/lower/upper are the cols_t slice and ``cols_t``
    carries the global edge index."""
    timestep:     str
    sigma_a_star: np.ndarray            # posterior std (cols_t,)
    lower:        np.ndarray            # a* − z·σ, clipped at the bound's l
    upper:        np.ndarray            # a* + z·σ; clipped at the bound's u
    diagnostics:  dict                  # trace_prior / trace_post / max_resid_hard / psd_min_diag / kappa_max / counts
    cols_t:       Optional[np.ndarray] = None  # global edge cols (the year's partition)
    bound_active: Optional[np.ndarray] = None  # pinned by a binding lower bound


@dataclass
class _PeriodReduction:
    """One period reduced at the QP's active set (:func:`_reduce_at_active_set`)."""
    keep:         np.ndarray            # bool (m_t,) — the rows of S_t
    bound_active: np.ndarray            # bool (n_t,) — lower bound binds: σ_a² → 0
    lower_bound:  np.ndarray            # (n_t,) — the bound row's l, NaN without one
    counts:       dict                  # JSON-safe diagnostics


@dataclass
class AggregateSpec:
    """K named linear totals ``wᵀa`` of the edges (#81): ``W`` is (n_edges × K),
    one column per name, over the global edge index; a column may span years.

    ``W`` carries no valuation: ``value`` and both covariances are in the unit of
    the edges a column sums, kt for one valuation and a meaningless Mass + CC mix
    for two. The caller keeps each column to one valuation (the report's Table 3
    filters ``valuation == "CC"``); nothing here checks it."""
    names: list
    W:     sp.spmatrix


@dataclass
class AggregateMoments:
    """The K totals of an :class:`AggregateSpec` at ``a*``, summed over years.
    Computed in memory; :meth:`KalmanUncProp.persist` does not store them."""
    names:            list
    value:            np.ndarray        # Wᵀa*
    cov_prior:        np.ndarray        # Wᵀ·diag(σ_a²)·W, σ_a conditioned
    cov_post:         np.ndarray        # the posterior covariance of Wᵀa*
    sigma_quadrature: np.ndarray        # √((W∘W)ᵀσ_a*²): the edges taken as independent


@dataclass
class _WhitenedQR:
    """One period's ``Mᵀ = Q R`` (:func:`_whitened_qr`): ``Q``'s rows
    are ``Mᵀ``'s nonzero rows in ``order``, indices into its ``n_rows`` rows (the
    live edges, then one per soft row)."""
    Q:      np.ndarray
    order:  np.ndarray
    n_rows: int


@dataclass
class UncPropResult:
    """Container returned by :meth:`BaseUncProp.compute`."""
    method:        str
    alpha:         float
    per_timestep:  dict[str, UncPropTimestep] = field(default_factory=dict)
    aggregates:    Optional[AggregateMoments] = None   # #81
    draws:         dict = field(default_factory=dict)   # year → (k, n_t) posterior deviations


# =============================================================================
# One year's posterior system
# =============================================================================

@dataclass
class PeriodRows:
    """One year's row slices of a ConstraintRun and its opt result, each over the
    year's ``rows_t`` (``G`` over ``cols_t`` too)."""
    G:           sp.csr_matrix
    c:           np.ndarray             # rhs
    hard:        np.ndarray             # bool, σ_c = 0
    sense:       np.ndarray             # "eq" / "le"
    lower_bound: np.ndarray             # bool, ADR 0039 lower-bound rows
    left_out:    np.ndarray             # bool, the scale-total ablation (all False otherwise)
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
            self._qr = _whitened_qr(G_k[:, self.live], self._sigma_live, sigma_c[red.keep])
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
        ``force_free`` (per column, #81) pin or free an edge whatever its bound's
        slack."""
        sigma_a2 = np.asarray(sigma_a, dtype=float) ** 2
        red = _reduce_at_active_set(rows, sigma_a2, bind_tol, rank_tol,
                                    force_pinned, force_free)
        return cls(red, rows.G.tocsr(), sigma_a2, np.asarray(sigma_c, dtype=float))

    def _leverage(self) -> np.ndarray:
        """The projector's diagonal over ``Mᵀ``'s rows; on the first n (the
        columns of ``G_k``) it is ``κ_i = σ²_{a,i} · g_iᵀ S⁻¹ g_i``, in [0, 1]."""
        qr_t = self._qr
        lev = np.zeros(qr_t.n_rows, dtype=np.float64)
        lev[qr_t.order] = np.einsum("ij,ij->i", qr_t.Q, qr_t.Q)
        return lev

    def _project(self, U: np.ndarray) -> np.ndarray:
        """``Qᵀv`` for each column ``u`` of ``U`` (n × K, over the live edges),
        padded to ``v = [u; 0]`` over the soft rows: ``‖Qᵀv‖² = (GΣw)ᵀS⁻¹(GΣw)``
        for ``u = diag(σ_a)·w``. No QR (no kept row) projects to nothing."""
        qr_t = self._qr
        if qr_t is None:
            return np.zeros((0, U.shape[1]))
        V = np.zeros((qr_t.order.size, U.shape[1]))
        on_edge = qr_t.order < U.shape[0]
        V[on_edge] = U[qr_t.order[on_edge]]
        return qr_t.Q.T @ V

    def aggregate(self, W_t: sp.csr_matrix, F_opt: np.ndarray) -> AggregateTerms:
        """The year's addends of the totals ``wᵀa*`` (#81): ``W_t`` is the year's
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
    would have been kept. ``force_pinned`` / ``force_free`` (per column, #81)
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
    condition number (#27). Rows of edges in no kept row are left out of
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


# =============================================================================
# ABC
# =============================================================================

class BaseUncProp(ABC):
    """Abstract base for posterior-uncertainty concretes.

    Every concrete owns its own algorithm (Cholesky / KKT-sensitivity /
    Monte Carlo / bounds-aware) but produces the same data contract:
    marginal σ and confidence bounds per (edge, timestep). An extension sketch,
    not a tested seam: the one concrete, :class:`KalmanUncProp`, adds the
    keyword-only arguments ``aggregates``, ``draws``, ``rng``, ``force_pinned``
    and ``force_free`` to the abstract ``compute(opt_run_id, alpha)``.
    """

    METHOD: str = ""

    @abstractmethod
    def compute(self, opt_run_id: str, alpha: float = 0.05) -> UncPropResult:
        """Run posterior uncertainty propagation for one optimisation run."""
        raise NotImplementedError


# =============================================================================
# Kalman / closed-form GLS concrete
# =============================================================================

class KalmanUncProp(BaseUncProp):
    """Closed-form posterior covariance: a QR of the whitened system per year.

    Per year, at the QP's active set:

      1. Pull σ_c(t) from the upstream :class:`ConstraintRun` and σ_a conditioned
         as the solver did.
      2. Reduce the year at the QP's active set at ``a*``
         and read the contraction ``κ`` off a QR of the whitened system, both in
         one :class:`PosteriorSystem`; ``σ²_{a*} = σ²_a · (1 − κ)``.
      3. ``lower / upper = a*(t) ± z_{1-α/2} · σ_{a*}(t)``, clipped at the
         structural zero.
      4. Diagnostics: ``trace_prior``, ``trace_post``, ``max_resid_hard``,
         ``psd_min_diag`` (``min σ_a*``, not a PSD check), ``kappa_max`` and the
         active-set counts.

    σ_a is conditioned with the same rules the solver used (shared
    helper in :mod:`pysuto._conditioning`). σ_c on hard rows is forced
    to exact zero so hard equalities contribute maximal variance
    reduction; soft rows receive a numerical floor only.
    """

    METHOD = "kalman"

    def __init__(
        self,
        opt_dir:     str = "data/proc/opt",
        const_dir:   str = "data/proc/const",
        uncprop_dir: str = "data/proc/uncprop",
        sigma_a_floor_abs:      Optional[float] = None,
        sigma_a_floor_rel:      Optional[float] = None,
        sigma_a_ceiling_factor: Optional[float] = None,
        sigma_c_floor:          Optional[float] = None,
        bind_tol:               float = DEFAULT_BIND_TOL,
        rank_tol:               float = DEFAULT_RANK_TOL,
        exclude_scale_totals:   bool  = DEFAULT_EXCLUDE_SCALE_TOTALS,
    ) -> None:
        self.opt_dir      = opt_dir
        self.const_dir    = const_dir
        self.uncprop_dir  = uncprop_dir
        # The σ conditioning floors: an explicit value overrides, None takes the
        # opt run's recorded one (compute); the attributes hold the effective values.
        self._floor_override = {k: v for k, v in (
            ("sigma_a_floor_abs",      sigma_a_floor_abs),
            ("sigma_a_floor_rel",      sigma_a_floor_rel),
            ("sigma_a_ceiling_factor", sigma_a_ceiling_factor),
            ("sigma_c_floor",          sigma_c_floor)) if v is not None}
        for k, v in {**DEFAULT_CONDITIONING, **self._floor_override}.items():
            setattr(self, k, v)
        self.bind_tol               = bind_tol
        self.rank_tol               = rank_tol
        self.exclude_scale_totals   = bool(exclude_scale_totals)
        # Set by compute(): until then the floor attributes are the defaults, not the
        # opt run's recorded ones, and persist() would store the wrong ones.
        self._computed   = False
        self._prior_mode: Optional[str] = None

        self._opt_registry     = OptimRunRegistry(opt_dir)
        self._const_registry   = ConstraintRunRegistry(const_dir)
        self._uncprop_registry = UncPropRunRegistry(uncprop_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        opt_run_id:   str,
        alpha:        float = 0.05,
        *,
        aggregates:   Optional[AggregateSpec] = None,
        draws:        Optional[Mapping[str, int]] = None,
        rng:          Optional[np.random.Generator] = None,
        force_pinned: Optional[np.ndarray] = None,
        force_free:   Optional[np.ndarray] = None,
    ) -> UncPropResult:
        """Posterior σ and interval of every edge × year, at the QP's active set.

        ``aggregates`` (#81) adds the covariance of K linear
        totals (:class:`AggregateMoments`); ``draws`` maps a year to a number of
        posterior deviation draws over its ``cols_t``, taken with ``rng``;
        ``force_pinned`` / ``force_free`` are boolean masks over every edge that
        pin, or free, an edge whatever its lower bound's slack."""
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1); got {alpha}")
        if draws and rng is None:
            raise ValueError("draws need a generator: pass rng=np.random.default_rng(seed)")

        # 1) Cross-stage hop: opt → const via opt's sidecar.
        opt_sidecar = self._opt_registry.load_sidecar(opt_run_id)
        const_run_id = (opt_sidecar.get("parents", {})
                                    .get("upstream", {})
                                    .get("const_run_id"))
        if not const_run_id:
            raise KeyError(
                f"OptimRun '{opt_run_id}' sidecar has no "
                f"parents.upstream.const_run_id — uncprop cannot proceed."
            )

        for k, v in {**recorded_conditioning(opt_sidecar.get("stage_config", {}),
                                             opt_run_id),
                     **self._floor_override}.items():
            setattr(self, k, v)
        self._prior_mode = opt_sidecar.get("stage_config", {}).get("prior_mode")
        if self._prior_mode == "warm":
            logger.warning(
                "OptimRun '%s' was solved with prior_mode='warm': its years are chained "
                "(a_prior(t) = a*(t-1)) and Stage 5 treats each year's prior as fixed, so "
                "the posterior ignores the cross-year covariance", opt_run_id)
        self._computed = True

        logger.info("Loading OptimRun '%s' (→ ConstraintRun '%s')",
                    opt_run_id, const_run_id)
        opt_results = self._opt_registry.load(opt_run_id)
        const_run   = self._const_registry.load(const_run_id)
        warn_if_prefix_block_run(opt_results, const_run)

        n_edges = const_run.G.shape[1]
        if aggregates is not None and aggregates.W.shape != (n_edges, len(aggregates.names)):
            raise ValueError(
                f"aggregates.W is {aggregates.W.shape}; it needs one row per edge and one "
                f"column per name: ({n_edges}, {len(aggregates.names)})"
            )
        for name, mask in (("force_pinned", force_pinned), ("force_free", force_free)):
            if mask is not None and (np.shape(mask) != (n_edges,)
                                     or np.asarray(mask).dtype != bool):
                raise ValueError(f"{name} is {np.asarray(mask).dtype} of shape {np.shape(mask)};"
                                 f" it needs a boolean entry per edge: ({n_edges},)")
        if force_pinned is not None and force_free is not None and (force_pinned
                                                                     & force_free).any():
            raise ValueError(f"{int((force_pinned & force_free).sum())} edges are both "
                             "force_pinned and force_free")
        unknown = sorted(set(draws or {}) - set(opt_results))
        if unknown:
            raise ValueError(f"draws name year(s) {unknown} that opt run {opt_run_id} lacks")

        if const_run.G_blocks:
            return self._compute_via_blocks(
                const_run, opt_results, alpha, aggregates=aggregates, draws=draws or {},
                rng=rng, force_pinned=force_pinned, force_free=force_free,
            )
        raise ValueError(
            f"ConstraintRun '{const_run_id}' has no G_blocks: Stage 5 runs on the block "
            f"path only, and Stage 4 solves no run without it (ADR 0042)"
        )

    def _compute_via_blocks(
        self,
        const_run,
        opt_results:  dict,
        alpha:        float,
        *,
        aggregates:   Optional[AggregateSpec] = None,
        draws:        Optional[Mapping[str, int]] = None,
        rng:          Optional[np.random.Generator] = None,
        force_pinned: Optional[np.ndarray] = None,
        force_free:   Optional[np.ndarray] = None,
    ) -> UncPropResult:
        """Per-t posterior from ``run.G_blocks[t]``: one year's rows and columns
        per timestep (the partition invariant of
        :func:`pysuto.constraints.partition.partition_G_by_time` makes ``G`` block
        diagonal by year). Results are year-local over ``cols_t``: a year's
        arrays hold that year's edges only, and the years add without covarying.

        Each year is one :class:`PosteriorSystem`, which serves its marginals,
        aggregates and draws (#81); this method validates the partition and loops."""
        _, sigma_a = condition_prior(
            const_run.a0, const_run.sigma_a,
            floor_abs      = self.sigma_a_floor_abs,
            floor_rel      = self.sigma_a_floor_rel,
            ceiling_factor = self.sigma_a_ceiling_factor,
        )

        rm            = const_run.row_meta
        hard_mask     = rm["is_hard"].to_numpy().astype(bool)
        sense         = rm["sense"].to_numpy()
        equality_mask = hard_mask & (sense == SENSE_EQ)
        lower_bound   = lower_bound_mask(rm)
        left_out      = (self._scale_total_mask(rm) if self.exclude_scale_totals
                         else np.zeros(len(rm), dtype=bool))
        row_time      = rm["time"].astype(str).to_numpy()

        z = z_alpha(alpha)

        if aggregates is not None:
            W   = sp.csr_matrix(aggregates.W, dtype=np.float64)
            K   = W.shape[1]
            agg = {"value": np.zeros(K), "cov_prior": np.zeros((K, K)),
                   "cov_post": np.zeros((K, K)), "quad2": np.zeros(K)}
        draws = draws or {}
        out_draws: dict[str, np.ndarray] = {}

        per_timestep: dict[str, UncPropTimestep] = {}
        for t_label, opt_t in opt_results.items():
            t_start = time.perf_counter()

            cols_t = const_run.edge_cols_by_t[t_label]
            rows_t = np.where(row_time == t_label)[0]
            self._check_partition(t_label, cols_t, rows_t, opt_t)
            rows = PeriodRows(
                G           = const_run.G_blocks[t_label].tocsr(),
                c           = np.asarray(const_run.timestep_data[t_label]["c"],
                                         dtype=float)[rows_t],
                hard        = hard_mask[rows_t],
                sense       = sense[rows_t],
                lower_bound = lower_bound[rows_t],
                left_out    = left_out[rows_t],
                residuals   = np.asarray(opt_t.residuals, dtype=float),
            )
            raw_sc = np.asarray(
                const_run.timestep_data[t_label]["sigma_c"], dtype=float,
            )[rows_t]
            ps = PosteriorSystem.at_active_set(
                rows, sigma_a[cols_t],
                condition_sigma_c(raw_sc, floor=self.sigma_c_floor, hard_mask=rows.hard),
                bind_tol     = self.bind_tol,
                rank_tol     = self.rank_tol,
                force_pinned = None if force_pinned is None else force_pinned[cols_t],
                force_free   = None if force_free is None else force_free[cols_t],
            )

            kappa_max = float(ps.kappa.max(initial=0.0))
            if kappa_max > KAPPA_WARN_ABOVE:
                logger.warning("t=%s: kappa reaches %.9g > 1; sigma_a*^2 is clipped at 0 "
                               "(the #27 failure: an ill-conditioned whitened system)",
                               t_label, kappa_max)
            if aggregates is not None:
                terms = ps.aggregate(W[cols_t], opt_t.F_opt)
                blk = np.ix_(terms.nz, terms.nz)
                agg["value"][terms.nz]  += terms.value
                agg["cov_prior"][blk]   += terms.cov_prior
                agg["cov_post"][blk]    += terms.cov_post
                agg["quad2"][terms.nz]  += terms.quad2
            if t_label in draws:
                out_draws[t_label] = ps.draws(int(draws[t_label]), rng)

            sigma_a_star_t = ps.sigma_a_star
            # Year-local output (REP §8.2): store only this period's cols_t
            # posterior. F_opt is already the year-local slice from the solver.
            # Clip at the bound row's own l only: ConstraintRun.l / u carry the
            # prior box and the zero pin, which reach the feasibility probe, not
            # the QP. A pinned edge within bind_tol below l keeps lower ≤ a*.
            half_width_t = z * sigma_a_star_t
            lower_t = opt_t.F_opt - half_width_t
            has_lb  = ~np.isnan(ps.lower_bound)
            lower_t[has_lb] = np.minimum(
                np.maximum(lower_t[has_lb], ps.lower_bound[has_lb]), opt_t.F_opt[has_lb],
            )
            upper_t = opt_t.F_opt + half_width_t

            # Per-t diagnostics: hard-row residual on the t-block only.
            em_t = equality_mask[rows_t]
            if em_t.any():
                resid_t = rows.G @ opt_t.F_opt - rows.c
                max_resid_hard = float(np.abs(resid_t[em_t]).max())
            else:
                max_resid_hard = 0.0
            if max_resid_hard > HARD_RESID_WARN_ABOVE:
                logger.warning("t=%s: a hard equality row is violated by %.3e kt at a* "
                               "(> %.0e)", t_label, max_resid_hard, HARD_RESID_WARN_ABOVE)
            # Traces over this year's own edges (cols_t): adding the other
            # years' untouched σ² would dilute the trace contraction ~n_t-fold.
            diagnostics = {
                "trace_prior":    float(ps.sigma_a2.sum()),
                "trace_post":     float(np.square(sigma_a_star_t).sum()),
                "max_resid_hard": max_resid_hard,
                "psd_min_diag":   float(sigma_a_star_t.min()),
                "kappa_max":      kappa_max,
                **ps.counts,
            }

            per_timestep[t_label] = UncPropTimestep(
                timestep     = t_label,
                sigma_a_star = sigma_a_star_t,
                lower        = lower_t,
                upper        = upper_t,
                diagnostics  = diagnostics,
                cols_t       = cols_t,
                bound_active = ps.bound_active,
            )

            trace_contraction = (1.0 - diagnostics["trace_post"] / diagnostics["trace_prior"]
                                 if diagnostics["trace_prior"] > 0.0 else 0.0)
            logger.info(
                "t=%s  σ_post: min=%.3e med=%.3e max=%.3e  trace_contraction=%.3f  "
                "time=%.2fs  (per-t: %d live of %d cols × %d of %d rows; "
                "%d bound-active, %d dependent hard rows dropped)",
                t_label,
                float(sigma_a_star_t.min()),
                float(np.median(sigma_a_star_t)),
                float(sigma_a_star_t.max()),
                trace_contraction,
                time.perf_counter() - t_start,
                ps.n_live, rows.G.shape[1], ps.counts["n_rows_kept"], rows.G.shape[0],
                ps.counts["n_bound_active"], ps.counts["n_hard_dependent"],
            )

        moments = None
        if aggregates is not None:
            moments = AggregateMoments(
                names            = list(aggregates.names),
                value            = agg["value"],
                cov_prior        = agg["cov_prior"],
                cov_post         = agg["cov_post"],
                sigma_quadrature = np.sqrt(agg["quad2"]),
            )
        return UncPropResult(
            method       = self.METHOD,
            alpha        = float(alpha),
            per_timestep = per_timestep,
            aggregates   = moments,
            draws        = out_draws,
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _scale_total_mask(row_meta) -> np.ndarray:
        """Rows that are scale totals or scrap level anchors
        (:data:`SCALE_TOTAL_VARIANTS`, read from ``type`` / ``variant``). A
        ``row_meta`` without those columns raises: the ablation would be a no-op."""
        missing = sorted({"type", "variant"} - set(row_meta.columns))
        if missing:
            raise ValueError(f"exclude_scale_totals reads row_meta columns {missing}, "
                             "which this ConstraintRun lacks")
        is_scale = ((row_meta["type"] == "sum")
                    & row_meta["variant"].isin(SCALE_TOTAL_VARIANTS))
        return is_scale.to_numpy()

    @staticmethod
    def _check_partition(t_label: str, cols_t: np.ndarray, rows_t: np.ndarray,
                         opt_t) -> None:
        """The opt result must be year-local over this period's own partition:
        its ``residuals`` are read row by row against ``rows_t``."""
        if opt_t.cols_t is None or opt_t.rows_t is None:
            raise ValueError(
                f"t={t_label}: the opt result has no cols_t / rows_t but the "
                "ConstraintRun is partitioned — re-solve on the block path"
            )
        if not (np.array_equal(np.asarray(opt_t.cols_t), np.asarray(cols_t))
                and np.array_equal(np.asarray(opt_t.rows_t), np.asarray(rows_t))):
            raise ValueError(
                f"t={t_label}: the opt result's cols_t / rows_t differ from the "
                "ConstraintRun's partition — the two runs do not belong together"
            )

    def persist(
        self,
        result:     UncPropResult,
        opt_run_id: str,
        label:      str = "",
        case:       Optional[dict] = None,
    ) -> str:
        """Persist *result* via :class:`UncPropRunRegistry`.

        ``case`` (``CaseSpec.ref()``) is recorded in the sidecar's ``stage_config``.

        Both ``opt_run_id`` and the (re-discovered) ``const_run_id`` are
        stamped into ``parents.upstream`` so downstream readers don't
        have to re-hop through the opt sidecar.
        """
        if not self._computed:
            raise RuntimeError("persist() before compute(): the sigma conditioning floors "
                               "are the recorded ones only once compute() has read the "
                               "opt run's sidecar")
        opt_sidecar = self._opt_registry.load_sidecar(opt_run_id)
        const_run_id = (opt_sidecar.get("parents", {})
                                    .get("upstream", {})
                                    .get("const_run_id", ""))
        parents = {
            "inputs":   {},
            "upstream": {
                "opt_run_id":   opt_run_id,
                "const_run_id": const_run_id,
            },
        }
        stage_config = {
            "method":                 result.method,
            "alpha":                  result.alpha,
            "sigma_a_floor_abs":      self.sigma_a_floor_abs,
            "sigma_a_floor_rel":      self.sigma_a_floor_rel,
            "sigma_a_ceiling_factor": self.sigma_a_ceiling_factor,
            "sigma_c_floor":          self.sigma_c_floor,
            "bind_tol":               self.bind_tol,
            "rank_tol":               self.rank_tol,
            "exclude_scale_totals":   self.exclude_scale_totals,
            "prior_mode":             self._prior_mode,
        }
        if case is not None:
            stage_config["case"] = dict(case)
        run_id = self._uncprop_registry.register(
            result,
            parents      = parents,
            stage_config = stage_config,
            label        = label,
        )
        logger.info("UncPropRun '%s' persisted to %s",
                    run_id, self._uncprop_registry.storage_dir)
        return run_id
