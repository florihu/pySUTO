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
raises), where ``S(t)`` is never formed: ``σ²_{a,i} · g_iᵀ S⁻¹ g_i`` is the leverage
of edge i in the whitened system ``M = [G_t · diag(σ_a), diag(σ_c)]`` (``S = M Mᵀ``),
read off a dense QR of ``Mᵀ`` (:class:`PosteriorSystem`), so it lies in [0, 1]. Forming
``S`` squares ``M``'s condition number; with σ_a spanning many orders of magnitude, an
LU of ``S`` can put the contraction outside [0, 1] on some edges.

a₀ and σ_a are the pair :meth:`_conditioning.Conditioning.prior_of` gives
with the same floor / ceiling rules the solver applied, so the posterior
is mathematically consistent with the ``a*`` the solver returned.
σ_c on hard rows is forced to exact zero; soft rows receive a numerical
floor only.

The posterior is the QP's linearisation at its active set at ``a*`` (ADR
0044), so it depends on ``a*`` through which rows and pins enter ``S(t)``: a hard
inequality row (``sense == "le"``) enters ``S(t)`` only where it
binds at ``a*`` (``G·a* − c ≥ −bind_tol``); a binding ADR 0039 lower bound
pins its edge (``σ_a² → 0``, ``σ_a* = 0``) instead of adding a row; a binding
band is an equality; slack rows drop out. Rows left without a live edge and
hard rows linearly dependent on the others (pivoted Cholesky of the scaled
hard block, ``rank_tol``) are dropped, so ``S(t)`` stays non-singular with
hard rows at exactly zero σ_c. Intervals clip at the structural zero only
(edges with a lower-bound row); ``l`` / ``u`` of the ConstraintRun carry the
prior box and the bound ``l = u = 0`` on a no-data edge, which never reached the QP.

``exclude_scale_totals`` (default off) leaves the scale totals and level
anchors (:data:`SCALE_TOTAL_VARIANTS`) out of ``S(t)``: an ablation that
measures how much of the contraction comes from the model's own Σ f_agg totals,
whose information the prior already carries. ``a*`` is untouched.

Aggregates (in memory only). The marginals do not give the σ
of a total ``wᵀa*``: the constraints correlate the edges, so adding their σ_a*
in quadrature misstates it. With ``u = diag(σ_a)·w`` on the live edges and
``v = [u; 0]`` padded over ``Mᵀ``'s soft rows, ``var(wᵀa*) = wᵀΣ_a w −
(GΣ_a w)ᵀ S⁻¹ (GΣ_a w) = ‖u‖² − ‖Qᵀv‖²``, read off the same QR as κ.
``compute(..., aggregates=AggregateSpec)`` returns the K×K prior and posterior
covariance of K such totals; the years are separate QPs, so their contributions
add and totals of different years never covary. ``draws`` returns posterior
draws ``diag(σ_a)·(I − QQᵀ)ξ`` (edge part, ξ ~ N(0, I) from the caller's
generator): they satisfy every kept hard row and pin exactly, and a smooth
function of a* gets its delta-method σ from them by finite differences.
``force_pinned`` / ``force_free`` override the slack rule edge by edge, for
degenerate bounds that sit at ``bind_tol``.

Derivation and decisions: ADR 0044.

Opt runs solved with ``prior_mode="warm"`` chain the years (``a_prior(t) =
a*(t−1)``), which this stage does not model: it linearises each year at its own
``a*`` with the prior fixed and adds the years without covariance, so on a warm
run the posterior is conditional on the previous year's optimum.
:meth:`KalmanUncProp.compute`
logs a warning on such a run and the sidecar records ``prior_mode``.

Public API
----------
- :class:`BaseUncProp` — ABC with single :meth:`compute` method (an extension
  sketch: the one concrete adds keyword-only arguments)
- :class:`KalmanUncProp` — closed-form GLS concrete subclass
- :mod:`pysuto.posterior` — one year at the active set (``PosteriorSystem``):
  reduction, QR, κ, aggregates and draws
- :class:`UncPropResult` / :class:`UncPropTimestep` — return dataclasses; a year
  carries its active set (``bound_active``, ``lower_bound``, ``keep``)
- :func:`require_active_set` — refuses a run that stores no active set
- :class:`PeriodDiagnostics` / :class:`UncPropConfig` — the records of a year's
  diagnostics and of what Stage 5 applied (the sidecar's keys, once)
- :class:`AggregateSpec` / :class:`AggregateMoments` — K linear totals of the
  edges and their posterior covariance
- :func:`z_alpha` — the interval half-width factor, shared with
  :mod:`pysuto.diag.stats.uncprop`
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Mapping, Optional

import numpy as np
import scipy.sparse as sp
from scipy.stats import norm

from ._conditioning import Conditioning
from .constraints.naming import SENSE_EQ
from .logging import get_logger
from .posterior import PeriodRows, PosteriorSystem, lower_bound_mask
from .registry import ConstraintRunRegistry, OptimRunRegistry, UncPropRunRegistry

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


# =============================================================================
# Return dataclasses
# =============================================================================

@dataclass(frozen=True)
class PeriodDiagnostics:
    """One year's diagnostics, the one definition of their keys.

    The sidecar's ``stage_summary.per_timestep`` stores :meth:`as_dict`, and the stats
    diag reads the fields. The first five are scalars of the year's posterior, the rest
    the active-set counts of :class:`pysuto.posterior.PosteriorSystem`.

    Parameters
    ----------
    trace_prior : float
        The trace of the prior covariance of the year.
    trace_post : float
        The trace of the posterior covariance of the year.
    max_resid_hard : float
        The largest residual of a hard row at ``a*``.
    psd_min_diag : float
        The smallest posterior σ_a*; it is not a PSD check.
    kappa_max : float
        The largest contraction κ.
    n_bound_active : int
        The edges pinned by a binding lower bound.
    n_bands_binding : int
        The inequality bands that bind and enter as equalities.
    n_hard_dependent : int
        The hard rows linearly dependent on the others, which are dropped.
    n_rows_kept : int
        The rows of ``S(t)``.
    n_scale_totals_left_out : int
        The scale totals left out by ``exclude_scale_totals``.
    n_forced_pinned : int
        The edges pinned by ``force_pinned``.
    n_forced_free : int
        The edges freed by ``force_free``.
    """
    trace_prior:             float
    trace_post:              float
    max_resid_hard:          float
    psd_min_diag:            float      # min σ_a*, not a PSD check
    kappa_max:               float
    n_bound_active:          int
    n_bands_binding:         int
    n_hard_dependent:        int
    n_rows_kept:             int
    n_scale_totals_left_out: int
    n_forced_pinned:         int
    n_forced_free:           int

    def as_dict(self) -> dict:
        """Return the fields as the sidecar stores them.

        Returns
        -------
        dict
            Field name to value.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping) -> "PeriodDiagnostics":
        """Return the record of a sidecar's per-year entry.

        Parameters
        ----------
        d : mapping
            The per-year entry.

        Returns
        -------
        PeriodDiagnostics
            The record.

        Raises
        ------
        ValueError
            If a key is missing or unknown.
        """
        names = [f.name for f in fields(cls)]
        if set(d) != set(names):
            raise ValueError(
                f"per-year diagnostics lack {sorted(set(names) - set(d))} and carry "
                f"unknown {sorted(set(d) - set(names))}: the run was written before "
                f"Stage 5 recorded its {len(names)} per-year diagnostics; re-run Stage 5 "
                "on its opt run (the arrays stay readable with np.load)")
        return cls(**{k: d[k] for k in names})


@dataclass(frozen=True)
class UncPropConfig:
    """What Stage 5 applied, as the ``stage_config`` of its sidecar records it.

    This is the one place where the keys and their defaults meet; the stats diag reads
    the record, never a dict.

    Parameters
    ----------
    conditioning : ``Conditioning``
        The σ conditioning of the opt run.
    bind_tol : float
        The tolerance (kt) below which a hard inequality row binds.
    rank_tol : float
        The pivot tolerance for hard rows that depend on the others.
    exclude_scale_totals : bool
        Whether the scale totals are left out of ``S(t)``, an ablation.
    prior_mode : str, optional
        The ``prior_mode`` of the opt run.
    """
    conditioning:         Conditioning = field(default_factory=Conditioning)
    bind_tol:             float = DEFAULT_BIND_TOL
    rank_tol:             float = DEFAULT_RANK_TOL
    exclude_scale_totals: bool  = DEFAULT_EXCLUDE_SCALE_TOTALS
    prior_mode:           Optional[str] = None

    def as_stage_config(self) -> dict:
        """Return the flat ``stage_config`` entries, the floors first.

        Returns
        -------
        dict
            The entries that the sidecar stores.
        """
        return {**self.conditioning.as_stage_config(),
                "bind_tol":             self.bind_tol,
                "rank_tol":             self.rank_tol,
                "exclude_scale_totals": self.exclude_scale_totals,
                "prior_mode":           self.prior_mode}

    @classmethod
    def from_stage_config(cls, stage_config: Mapping) -> "UncPropConfig":
        """Return the record of an uncprop sidecar's ``stage_config``.

        Parameters
        ----------
        stage_config : mapping
            The ``stage_config`` of the sidecar.

        Returns
        -------
        UncPropConfig
            The record.

        Raises
        ------
        ValueError
            If a key is missing; a run from before the record lacks some.
        """
        floors = Conditioning().as_stage_config()
        names  = [*floors, "bind_tol", "rank_tol", "exclude_scale_totals", "prior_mode"]
        missing = [k for k in names if k not in stage_config]
        if missing:
            raise ValueError(f"the uncprop stage_config lacks {missing}: the run was "
                             "written before Stage 5 recorded them; re-run Stage 5 "
                             "on its opt run")
        return cls(
            conditioning         = Conditioning(
                **{k: float(stage_config[k]) for k in floors}),
            bind_tol             = float(stage_config["bind_tol"]),
            rank_tol             = float(stage_config["rank_tol"]),
            exclude_scale_totals = bool(stage_config["exclude_scale_totals"]),
            prior_mode           = stage_config["prior_mode"],
        )


@dataclass
class UncPropTimestep:
    """Per-timestep posterior summary, year-local.

    ``bound_active``, ``lower_bound`` and ``keep`` are the year's active set at ``a*``,
    persisted so a reader never recomputes it.

    Parameters
    ----------
    timestep : str
        The period label.
    sigma_a_star : numpy.ndarray
        The posterior standard deviation over ``cols_t``.
    lower : numpy.ndarray
        ``a* − z·σ``, clipped at the lower bound of the edge.
    upper : numpy.ndarray
        ``a* + z·σ``, clipped at the upper bound of the edge.
    diagnostics : PeriodDiagnostics
        The diagnostics of the year.
    cols_t : numpy.ndarray, optional
        The global edge columns of the year.
    bound_active : numpy.ndarray, optional
        Boolean over ``cols_t``: the edge is pinned by a lower bound.
    lower_bound : numpy.ndarray, optional
        The ``l`` of the bound row over ``cols_t``, or NaN.
    keep : numpy.ndarray, optional
        Boolean over ``rows_t``: the row belongs to ``S(t)``.
    """
    timestep:     str
    sigma_a_star: np.ndarray            # posterior std (cols_t,)
    lower:        np.ndarray            # a* − z·σ, clipped at the bound's l
    upper:        np.ndarray            # a* + z·σ; clipped at the bound's u
    diagnostics:  PeriodDiagnostics
    cols_t:       Optional[np.ndarray] = None  # global edge cols (the year's partition)
    bound_active: Optional[np.ndarray] = None  # bool (cols_t,): pinned by a lower bound
    lower_bound:  Optional[np.ndarray] = None  # (cols_t,): the bound row's l, or NaN
    keep:         Optional[np.ndarray] = None  # bool (rows_t,): the rows of S(t)


@dataclass
class AggregateSpec:
    """K named linear totals ``wᵀa`` of the edges: ``W`` is (n_edges × K),
    one column per name, over the global edge index; a column may span years.

    ``W`` carries no valuation: ``value`` and both covariances are in the unit of
    the edges a column sums, kt for one valuation and a meaningless Mass + CC mix
    for two. The caller keeps each column to one valuation; nothing here checks it."""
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
class UncPropResult:
    """The result of :meth:`BaseUncProp.compute`.

    Parameters
    ----------
    method : str
        The method that computed it.
    alpha : float
        The interval level: the intervals have coverage ``1 − alpha``.
    per_timestep : dict, optional
        Period label to :class:`UncPropTimestep`.
    aggregates : ``AggregateMoments``, optional
        The totals asked for, in memory only.
    draws : dict, optional
        Year to the posterior draws ``(k, n_t)``.
    """
    method:        str
    alpha:         float
    per_timestep:  dict[str, UncPropTimestep] = field(default_factory=dict)
    aggregates:    Optional[AggregateMoments] = None   # #81
    draws:         dict = field(default_factory=dict)   # year → (k, n_t) posterior deviations


# The optional per-year arrays of an uncprop run, stored beside the three marginals;
# the registry saves and loads them by these names.
YEAR_ARRAYS = ("cols_t", "bound_active", "lower_bound", "keep")


def require_active_set(result, run_id: str = "") -> None:
    """Raise ``ValueError`` unless every year of ``result`` carries the persisted
    active set (``bound_active``, ``lower_bound``, ``keep``) over the block path's
    ``cols_t``: a run written before Stage 5 stored them is re-run, not recomputed."""
    bare = [t for t, ts in result.per_timestep.items()
            if any(getattr(ts, k) is None for k in YEAR_ARRAYS)]
    if bare:
        raise ValueError(
            f"uncprop run {run_id!r} was written before Stage 5 persisted `lower_bound` "
            f"and `keep` (year(s) {bare}): re-run Stage 5 on its opt run; the stored "
            "arrays stay readable with np.load")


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
        """Run posterior uncertainty propagation for one optimisation run.

        Parameters
        ----------
        opt_run_id : str
            The opt run to propagate.
        alpha : float, default 0.05
            The interval level: the intervals have coverage ``1 − alpha``.

        Returns
        -------
        UncPropResult
            The marginal σ and the interval of every edge and year.
        """
        raise NotImplementedError


# =============================================================================
# Kalman / closed-form GLS concrete
# =============================================================================

class KalmanUncProp(BaseUncProp):
    """Closed-form posterior covariance: a QR of the whitened system per year.

    Parameters
    ----------
    opt_dir : str, default "data/proc/opt"
        The opt run store.
    const_dir : str, default "data/proc/const"
        The constraint run store.
    uncprop_dir : str, default "data/proc/uncprop"
        The uncprop run store.
    sigma_a_floor_abs : float, optional
        The absolute floor of σ_a; None takes the one that the opt run recorded.
    sigma_a_floor_rel : float, optional
        The floor of σ_a relative to ``|a_0|``; None takes the recorded one.
    sigma_a_ceiling_factor : float, optional
        The ceiling of σ_a as a factor of the largest finite σ_a; None takes the
        recorded one.
    sigma_c_floor : float, optional
        The floor of σ_c on soft rows; None takes the recorded one.
    bind_tol : float
        The tolerance (kt) below which a hard inequality row binds.
    rank_tol : float
        The pivot tolerance for hard rows that depend on the others.
    exclude_scale_totals : bool
        Leave the scale totals out of ``S(t)``, an ablation.

    Notes
    -----
    Per year, at the QP's active set:

      1. Pull σ_c(t) from the upstream ``ConstraintRun`` and σ_a conditioned
         as the solver did.
      2. Reduce the year at the QP's active set at ``a*``
         and read the contraction ``κ`` off a QR of the whitened system, both in
         one :class:`~pysuto.posterior.PosteriorSystem`; ``σ²_{a*} = σ²_a · (1 − κ)``.
      3. ``lower / upper = a*(t) ± z_{1-α/2} · σ_{a*}(t)``, clipped at the
         structural zero.
      4. Diagnostics: ``trace_prior``, ``trace_post``, ``max_resid_hard``,
         ``psd_min_diag`` (``min σ_a*``, not a PSD check), ``kappa_max`` and the
         active-set counts.

    σ_a is conditioned with the same rules the solver used (shared
    helper in ``pysuto._conditioning``). σ_c on hard rows is forced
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
        self.conditioning = replace(Conditioning(), **self._floor_override)
        self.bind_tol               = bind_tol
        self.rank_tol               = rank_tol
        self.exclude_scale_totals   = bool(exclude_scale_totals)
        # Set by compute(): until then ``conditioning`` is the defaults, not the opt
        # run's recorded floors, and persist() would store the wrong ones.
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
        """Compute the posterior σ and interval of every edge and year.

        The posterior is the QP's linearisation at its active set at ``a*``. On an opt
        run solved with ``prior_mode="warm"`` it is conditional on the previous year's
        optimum, and a warning is logged.

        Parameters
        ----------
        opt_run_id : str
            The opt run to propagate.
        alpha : float, default 0.05
            The interval level: the intervals have coverage ``1 − alpha``.
        aggregates : ``AggregateSpec``, optional
            K linear totals; adds their prior and posterior covariance
            (``AggregateMoments``).
        draws : mapping, optional
            Year to the number of posterior draws over its ``cols_t``; needs
            ``rng``.
        rng : numpy.random.Generator, optional
            The generator for ``draws``.
        force_pinned, force_free : numpy.ndarray, optional
            Boolean masks over every edge that pin, or free, an edge whatever the slack
            of its lower bound.

        Returns
        -------
        UncPropResult
            The marginals, intervals and active sets by year.

        Raises
        ------
        ValueError
            If ``alpha`` is outside (0, 1), ``draws`` has no ``rng`` or names a year the
            opt run lacks, ``aggregates`` or a mask is malformed, or the run has no
            ``G_blocks``.
        KeyError
            If the opt sidecar names no const parent.
        """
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

        recorded = Conditioning.from_stage_config(
            opt_sidecar.get("stage_config", {}), opt_run_id)
        self.conditioning = replace(recorded, **self._floor_override)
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
        aggregates and draws; this method validates the partition and loops."""
        _, sigma_a = self.conditioning.prior_of(const_run)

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
            # Release the previous year's dense Q before this year's QR is built:
            # Stage 5's peak memory holds one year's, not two.
            ps = rows = None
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
                self.conditioning.sigma_c(raw_sc, rows.hard),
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
            diagnostics = PeriodDiagnostics(
                trace_prior    = float(ps.sigma_a2.sum()),
                trace_post     = float(np.square(sigma_a_star_t).sum()),
                max_resid_hard = max_resid_hard,
                psd_min_diag   = float(sigma_a_star_t.min()),
                kappa_max      = kappa_max,
                **ps.counts,
            )

            per_timestep[t_label] = UncPropTimestep(
                timestep     = t_label,
                sigma_a_star = sigma_a_star_t,
                lower        = lower_t,
                upper        = upper_t,
                diagnostics  = diagnostics,
                cols_t       = cols_t,
                bound_active = ps.bound_active,
                lower_bound  = ps.lower_bound,
                keep         = ps.keep,
            )

            trace_contraction = (1.0 - diagnostics.trace_post / diagnostics.trace_prior
                                 if diagnostics.trace_prior > 0.0 else 0.0)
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
                ps.n_live, rows.G.shape[1], diagnostics.n_rows_kept, rows.G.shape[0],
                diagnostics.n_bound_active, diagnostics.n_hard_dependent,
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
        overrides:  Optional[dict] = None,
    ) -> str:
        """Persist a result via ``UncPropRunRegistry``.

        Both ``opt_run_id`` and the const run id, read from the opt sidecar, are stamped
        into ``parents.upstream`` so that downstream readers need not hop through the
        opt sidecar.

        Parameters
        ----------
        result : UncPropResult
            The result of :meth:`compute`.
        opt_run_id : str
            The opt run that was propagated.
        label : str, default ""
            The label of the run in the registry.
        case : dict, optional
            ``CaseSpec.ref()``; recorded in the ``stage_config`` of the sidecar.
        overrides : dict, optional
            The ``--set`` knobs; recorded in the ``stage_config`` of the sidecar.

        Returns
        -------
        str
            The uncprop run id.

        Raises
        ------
        RuntimeError
            If :meth:`compute` has not run, so the floors are not yet the recorded ones.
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
            "method": result.method,
            "alpha":  result.alpha,
            **UncPropConfig(
                conditioning         = self.conditioning,
                bind_tol             = self.bind_tol,
                rank_tol             = self.rank_tol,
                exclude_scale_totals = self.exclude_scale_totals,
                prior_mode           = self._prior_mode,
            ).as_stage_config(),
        }
        if overrides is not None:
            stage_config["overrides"] = dict(overrides)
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
