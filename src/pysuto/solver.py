"""
solver.py
=========
Stage 4 — the σ-weighted QP orchestrator (ADR 0042).

:class:`Solver` loads a persisted :class:`pysuto.constraints.ConstraintRun`, conditions
the prior, and per period builds one neutral standard-form QP
(:class:`pysuto.qp.QPProblem`) over ``x = [a; ε]``. It owns the model: the σ weights in
``P`` and ``q``, the warm or cold prior, and the slack ``ε`` that realises every soft row
(``G a − ε = c``). An injected **QP backend** (:class:`pysuto.qp.QPBackend`, in practice
:class:`pysuto.clarabel_backend.ClarabelBackend`) solves it and reports a neutral
status; the orchestrator accepts ``solved`` and ``solved_inaccurate`` and raises on
``failed``, quoting the backend's raw status. This module imports no numerical solver.

A feasibility probe precedes the solves: per period, a zero-objective QP over that
period's hard rows and its edges' bounds ``l ≤ a ≤ u``, solved through the same
backend. Cold runs probe and solve their periods on a thread pool of ``n_workers``
(**parallel solve**, #70), each period in its own backend call; warm runs are a chain
and run serially, with the backend asked to reuse its factorisation across periods.

Each period's rows, σ conditioning, QP, probe and score live in
:class:`pysuto.period.PeriodQP` (row layout and its three groups included); the
orchestrator builds one per period and reads its answer back through it.

Public API
----------
- :class:`OptimResult` — per-timestep solution + diagnostics
- :class:`Solver` — load, solve_all, persist
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ._conditioning import (
    SIGMA_A_CEILING_FACTOR, SIGMA_A_FLOOR_ABS, SIGMA_A_FLOOR_REL, SIGMA_C_FLOOR,
    Conditioning,
)
from . import acc_store
from ._platform import THREADS_AVAILABLE
from .acc import EDGE_UNIVERSE_ROLE_KEYS
from .acc_store import check_built_acc
from .constraints import ConstraintRun
from .input_registry import InputRegistry
from .period import QP_VARIABLES, PeriodQP
from .qp import SOLVED, SOLVED_INACCURATE, QPBackend
from .registry import ConstraintRunRegistry, OptimRunRegistry
from .logging import get_logger

logger = get_logger("pysuto.solver")

# Without threads (a browser runtime) every period is solved on the calling thread and each
# in a fresh backend call, as a parallel run solves it: continuing the factorisation of the
# year before stops at another point inside the gap tolerance.


# =============================================================================
# OptimResult
# =============================================================================

@dataclass
class OptimResult:
    """One timestep's solver output."""
    timestep:      str
    F_opt:         np.ndarray      # (E,)
    eps_opt:       np.ndarray      # (n_slack,) — slack on soft rows in original row order
    c_star:        np.ndarray      # (M,) — c + ε (ε=0 for hard rows). Diagnostic.
    residuals:     np.ndarray      # (M,) — G @ F_opt - c (original row order)
    objective:     float           # J − Σ(a_prior/σ_a)², the flows form's cost, under
                                   # either qp_variables (#33)
    iterations:    int
    solve_time_s:  float
    solver_status: str             # neutral: solved | solved_inaccurate (ADR 0042)
    convergence:   dict            # the backend's final info snapshot (JSON-safe scalars)
    # F_opt/residuals/c_star are the year-local slices over these global indices.
    cols_t:        np.ndarray      # global edge cols for this t
    rows_t:        np.ndarray      # global constraint rows for this t
    # The per-period prior mean actually used in the objective q-vector (cols_t order):
    # warm = a_post(t-1), cold = f_agg(t).
    a_prior:       np.ndarray
    # The backend's per-iteration history, a structured array whose dtype the backend
    # owns (ClarabelBackend: pysuto.clarabel_backend.ITER_DTYPE). None when it keeps none.
    iter_history:  Optional[np.ndarray] = None
    # Which backend solved it and its own status string (ADR 0042). "" when not
    # recorded; the registry fills "clarabel" and the raw status on runs written
    # before the split.
    backend:        str = ""
    backend_status: str = ""


# =============================================================================
# Solver
# =============================================================================

# Which periods the feasibility probe covers before the solves (solve_all, #104): every
# requested period ("all") or none ("none", a sweep point). The first-period-only
# probe is gone: a per-period probe is ≈ 1/30 of the full-G one (ADR 0042).
FEASIBILITY_CHECKS = ("all", "none")


class Solver:
    """
    σ-weighted QP orchestrator for Stage 4; the numerics are the injected ``backend``'s.

    Modelling decisions (locked in design grilling):

    - **Warm-start prior across time** (``prior_mode='warm'``, opt-in; the default is
      ``'cold'`` as in the drivers; ADR 0009).
      The per-period prior mean ``a_prior(t)`` in the objective is the
      previous timestep's optimum, aligned by **edge template**
      ``(from_id, to_id, valuation)`` since each year occupies disjoint
      global columns (``cols_t``):

          a_prior(0) = f_agg                    (cold seed, the year-0 a_prior)
          a_prior(t) = a_post(t-1) | template   for t > 0

      ``prior_mode='cold'`` (the default) disables the chain: every year uses its own cold
      seed ``timestep_data[t]["a_prior"]`` (= f_agg sliced to year t). The
      actually-used ``a_prior(t)`` is stored on each ``OptimResult``.
      σ_a is held constant across timesteps (conditioned once from the cold
      prior): the prior mean drifts forward but the prior precision does not.
      Consequence: each warm year's optimum depends on every prior year
      through the chained prior.
      The chain runs in the order of the requested ``timesteps`` (the run's own
      order when ``None``): the first requested period takes the cold seed and each
      next one the posterior of the one before it in the list, so a subset or a
      non-chronological list chains whatever it is given and the sidecar still says
      ``prior_mode: warm``. The reference copper chain is cold.
      *Historical note:* the block path previously wrote ``a_0[cols_t]=F_opt_t``
      into the same (disjoint) year-t columns it had just read, so the
      carry-forward was a silent no-op and every year fell back to the
      time-replicated f_agg. The template-aligned chain below fixes that.
    - Cross-timestep speedup is the backend's: a serial run asks it to ``reuse`` its
      factorisation, which only the backend can honour (``P`` and ``A`` are
      time-invariant when no builder emits year-specific coefficients) — a
      *numerical* warm-start, distinct from the *prior* warm-start above. A parallel
      solve gives every period its own call and no reuse.
    - Hard rows (equalities and ``≤`` rows) are enforced exactly. The
      feasibility probe rules out impossible problems before the main solve and
      halts on any infeasibility.

    Σ_a conditioning
    ----------------
    A floor and a ceiling are applied to ``sigma_a`` to bound the
    condition number of ``Σ_a^{-1}``:

        floor   = max(σ_a_floor_abs,  σ_a_floor_rel · |a_0|)
        ceiling = σ_a_ceiling_factor · max(finite σ_a)

    Defaults give ~12 orders of magnitude condition number.
    A NaN in ``a_0`` or ``sigma_a`` raises ``ValueError`` (NaN is "not covered", never
    filled), as does a soft row whose ``sigma_c`` is NaN or at or below the floor.

    QP variables (#33)
    ------------------
    ``qp_variables='flows'`` solves for ``a``: ``q = −2·Σ_a^{-1}·a_prior`` and the
    backend's cost is J − Σ(a_prior/σ_a)². ``'defects'`` (the default, as in the drivers)
    solves the same QP for the defect ``d = a − a_prior`` (same P and A, ``q = 0``,
    ``b = c − G·a_prior``), so its cost is J itself. ``F_opt`` comes back as
    ``a_prior + d`` and ``objective`` in the flows convention (J − Σ(a_prior/σ_a)²)
    either way; ``convergence`` and ``iter_history`` keep the backend's own cost.
    gap_rel's denominator is that cost, so the same ``tol_gap_rel`` is ~10× tighter in
    absolute terms under ``'defects'`` (J ≈ 1e5 against |J − Σ(a_prior/σ_a)²| ≈ 1e6 on
    copper). The feasibility probe has no σ-weighted cost.
    """

    def __init__(
        self,
        backend:   QPBackend,
        const_dir: str = "data/proc/const",
        opt_dir:   str = "data/proc/opt",
        acc_dir:   str = "data/proc/acc",
        input_dir: str = "data/input",
        sigma_a_floor_abs:      float = SIGMA_A_FLOOR_ABS,
        sigma_a_floor_rel:      float = SIGMA_A_FLOOR_REL,
        sigma_a_ceiling_factor: float = SIGMA_A_CEILING_FACTOR,
        sigma_c_floor:          float = SIGMA_C_FLOOR,
        verbose_first_solve:    bool  = True,
        prior_mode:             str   = "cold",
        n_workers:              int   = 1,
        qp_variables:           str   = "defects",
    ) -> None:
        if prior_mode not in ("warm", "cold"):
            raise ValueError(
                f"prior_mode must be 'warm' or 'cold', got {prior_mode!r}"
            )
        if qp_variables not in QP_VARIABLES:
            raise ValueError(
                f"qp_variables must be 'flows' or 'defects', got {qp_variables!r}"
            )
        if n_workers < 1:
            raise ValueError(f"n_workers must be ≥ 1, got {n_workers}")
        if n_workers > 1 and prior_mode == "warm":
            raise ValueError(
                f"n_workers={n_workers} needs prior_mode='cold': a warm run is a "
                f"chain (a_prior(t) = a*(t-1)) and is solved in period order"
            )
        self.backend                = backend
        self.const_dir              = const_dir
        self.opt_dir                = opt_dir
        self.acc_dir                = acc_dir
        self.input_dir              = input_dir
        self.prior_mode             = prior_mode
        if n_workers > 1 and not THREADS_AVAILABLE:
            logger.info("no threads in this runtime: n_workers=%d becomes 1", n_workers)
        self.n_workers              = n_workers if THREADS_AVAILABLE else 1
        self.qp_variables           = qp_variables
        self.conditioning           = Conditioning(
            sigma_a_floor_abs, sigma_a_floor_rel, sigma_a_ceiling_factor, sigma_c_floor)
        self.verbose_first_solve    = verbose_first_solve
        # How the last solve_all ran (worker threads, backend and its settings,
        # wall-clock) and the inputs it read (the acc of a warm run); persist() writes
        # them into the sidecar.
        self._solve_config:  dict = {}
        self._solve_summary: dict = {}
        self._solve_inputs:  dict = {}

        self._const_registry = ConstraintRunRegistry(const_dir)
        self._opt_registry   = OptimRunRegistry(opt_dir)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_run(self, run_id: str) -> ConstraintRun:
        logger.info("Loading ConstraintRun '%s' from %s", run_id, self.const_dir)
        cr = self._const_registry.load(run_id)
        logger.info(
            "  G shape=%s  edges=%d  timesteps=%d",
            cr.G.shape, cr.G.shape[1], len(cr.timestep_data),
        )
        return cr

    # ------------------------------------------------------------------
    # Per-period parallel map
    # ------------------------------------------------------------------

    def _map_periods(self, labels: list, fn: Callable, what: str) -> dict:
        """``{t: fn(t)}`` over ``labels``. One worker: a plain loop, the first
        exception propagates. Several (cold only): a thread pool of ``min(n_workers,
        periods)`` threads — the backends release the GIL in ``solve()`` (8 periods of
        const_20261012_113828_12c562c7 took 63.3 s on 8 threads vs 549 s serially,
        bit-identical, #70). The first failed period cancels the periods not yet
        started; the RuntimeError names every period that failed, and nothing is
        returned."""
        if self.n_workers == 1:
            return {t: fn(t) for t in labels}
        n_threads = min(self.n_workers, len(labels))
        logger.info("%s: %d periods on %d threads", what, len(labels), n_threads)
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            fut_by_t = {t: pool.submit(fn, t) for t in labels}
            for fut in as_completed(fut_by_t.values()):
                if fut.exception() is not None:
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
        # Leaving the with-block waited for the periods already running.
        failed = {t: f.exception() for t, f in fut_by_t.items()
                  if not f.cancelled() and f.exception() is not None}
        if failed:
            raise RuntimeError(
                f"{what} failed in {len(failed)} period(s) "
                f"{sorted(failed)}; periods not yet started were cancelled — "
                + " | ".join(str(e) for e in failed.values())
            ) from next(iter(failed.values()))
        return {t: fut_by_t[t].result() for t in labels}

    # ------------------------------------------------------------------
    # Feasibility probe
    # ------------------------------------------------------------------

    def feasibility_check(self, period: PeriodQP) -> None:
        """
        Halt if the hard rows of ``period`` (equalities + ``≤`` rows) plus its edges'
        flow bounds are infeasible. Solves the period's feasibility-only QP
        (:meth:`PeriodQP.probe`) through the backend.
        """
        res = self.backend.solve(period.probe())
        if res.status not in (SOLVED, SOLVED_INACCURATE):
            raise RuntimeError(
                f"Feasibility check FAILED at timestep {period.label!r}: "
                f"{self.backend.name} status={res.raw_status}. "
                f"Hard rows with the largest |G·a - c| at the solver's last point "
                f"(a hint, not the conflicting set): {period.explain_infeasible(res.x)}. "
                f"A data contradiction is fixed in the input, never by dropping the row "
                f"or loosening σ (ADR 0019, 0035): check the inputs behind these rows "
                f"(the params row of a ratio band, the feed behind a scale total), "
                f"correct the one that is wrong and rebuild the ConstraintRun."
            )

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------

    def solve_all(
        self,
        run_id:    str,
        timesteps: Optional[list] = None,
        feasibility_check: str = "all",
    ) -> dict[str, OptimResult]:
        """
        Solve every requested timestep. Performs the feasibility probe first;
        halts if any probed timestep is infeasible.

        Parameters
        ----------
        feasibility_check:
            Which timesteps the probe covers before any solve: ``"all"`` (default; one
            zero-objective QP per requested period, on the same thread pool as the
            solves) or ``"none"`` (a sweep point, #104). Without the probe an
            infeasible period still raises in its own solve — any ``failed`` status
            does — only not localised by it.
        """
        if feasibility_check not in FEASIBILITY_CHECKS:
            raise ValueError(
                f"feasibility_check={feasibility_check!r}; expected one of "
                f"{FEASIBILITY_CHECKS} (the first-period-only probe is gone: the probe "
                f"is per period, ADR 0042)")
        run = self.load_run(run_id)

        if timesteps is None:
            ts_labels = list(run.timestep_data.keys())
        else:
            ts_labels = [str(t) for t in timesteps]
            missing = set(ts_labels) - set(run.timestep_data.keys())
            if missing:
                raise KeyError(f"timesteps not in run: {sorted(missing)}")

        check_labels = ts_labels if feasibility_check == "all" else []

        # A failed call must not leave the previous call's facts for persist().
        self._solve_config, self._solve_summary, self._solve_inputs = {}, {}, {}
        if not run.G_blocks:
            raise ValueError(
                f"constraint run {run_id!r} has no per-period partition (G_blocks): "
                f"Stage 4 solves one QP per period and the full-G path is gone; "
                f"rebuild the run with Stage 3"
            )
        t0 = time.perf_counter()
        results = self._solve_all_via_blocks(run, ts_labels, check_labels)
        settings = dict(self.backend.settings)
        self._solve_config = {
            "n_workers":        min(self.n_workers, len(ts_labels)),
            "qp_variables":     self.qp_variables,
            "backend":          self.backend.name,
            "backend_settings": settings,
            **self.conditioning.as_stage_config(),
        }
        # Persisted before the backend split under these names (#70); kept.
        for k in ("max_threads", "direct_solve_method"):
            if k in settings:
                self._solve_config[k] = settings[k]
        # Wall-clock after loading: feasibility probe + period solves.
        self._solve_summary = {"solve_wall_s": time.perf_counter() - t0}
        return results

    def _solve_all_via_blocks(
        self,
        run:       ConstraintRun,
        ts_labels: list[str],
        check_labels: list[str],
    ) -> dict[str, OptimResult]:
        """Per-t solve path using run.G_blocks: each per-t QP is ~30× smaller than a
        full-G one. Cold runs with ``n_workers > 1`` probe and solve their periods
        concurrently, one backend call each. Otherwise the periods run in order and
        the backend is asked to ``reuse`` its factorisation (it does so only for
        structurally identical consecutive periods)."""
        prior = self.conditioning.prior_of(run)

        def period_of(t: str) -> PeriodQP:
            # Built in the worker that probes or solves the year and freed with it.
            return PeriodQP(run, t, self.conditioning, prior=prior,
                            qp_variables=self.qp_variables)

        if check_labels:
            logger.info("Feasibility pre-check on %d/%d timesteps…",
                        len(check_labels), len(ts_labels))
            t0 = time.perf_counter()
            self._map_periods(check_labels,
                              lambda t: self.feasibility_check(period_of(t)),
                              "Parallel feasibility check")
            logger.info("Feasibility pre-check passed (%.1f s).", time.perf_counter() - t0)

        if self.n_workers > 1:
            return self._map_periods(
                ts_labels, lambda t: self._solve_period(period_of(t)), "Parallel solve")

        # Edge-template map for the warm-start carry-forward: a_prior(t)=a_post(t-1)
        # aligned by (from_id,to_id,valuation), since cols_t are disjoint per year.
        acc_ws = None
        if self.prior_mode == "warm":
            acc_ws = self._warm_prior_acc(run)
            self._solve_inputs = {"acc": dict(run.acc_ref)}    # the input it read

        results: dict[str, OptimResult] = {}
        prev_cols: Optional[np.ndarray] = None
        prev_F:    Optional[np.ndarray] = None

        for k, t in enumerate(ts_labels):
            period = period_of(t)
            # Per-period prior mean a_prior(t): warm → a_post(t-1) aligned by
            # template; cold seed (t0, or every year in cold mode) → conditioned
            # f_agg slice.
            a_prior_t = period.a_seed.copy()
            if self.prior_mode == "warm" and prev_F is not None:
                g   = acc_ws.warm_start_gather(prev_cols, period.cols)
                hit = g >= 0
                a_prior_t[hit] = prev_F[g[hit]]

            results[t] = self._solve_period(
                period, a_prior_t,
                # the first period starts from a fresh instance; without threads none reuses
                reuse   = k > 0 and THREADS_AVAILABLE,
                verbose = self.verbose_first_solve and k == 0,
            )

            # Carry this period's posterior forward as next year's warm prior,
            # aligned to t+1's edges by template (warm_start_gather above). The
            # old in-place a_0_t_global[cols_t]=F_opt write was a no-op (cols_t
            # are disjoint per year, so a later year never read it).
            prev_cols, prev_F = period.cols, results[t].F_opt

        return results

    def _warm_prior_acc(self, run: ConstraintRun):
        """The built AccountingStructure a warm run aligns each year's prior by
        (#53): its build record checked against the const run's acc ref (the two acc
        input versions' edge universes, read from ``input_dir``), then loaded from
        ``acc_dir``.

        Raises
        ------
        ValueError
            The const run names no acc id and version, or the structure was built from
            an acc input version with another edge universe.
        RuntimeError
            The structure cannot be loaded from ``acc_dir``.
        """
        check_built_acc(self.acc_dir, run.acc_ref,
                        InputRegistry("acc", root=self.input_dir),
                        EDGE_UNIVERSE_ROLE_KEYS)
        try:
            return acc_store.load(run.acc_id, storage_dir=self.acc_dir)
        except (AssertionError, OSError) as exc:
            raise RuntimeError(
                f"warm prior: AccountingStructure {run.acc_id!r} cannot be loaded from "
                f"{self.acc_dir} ({exc}); a warm run aligns each year's prior to the "
                f"previous year's posterior by edge template"
            ) from exc

    def _solve_period(
        self,
        period:    PeriodQP,
        a_prior:   Optional[np.ndarray] = None,
        reuse:     bool = False,
        verbose:   bool = False,
    ) -> OptimResult:
        """Formulate ``period``'s QP for ``a_prior`` (default: its cold seed), solve it
        through the backend and return its OptimResult. ``reuse`` asks the backend to
        keep its factorisation from the previous period (serial path only); a ``failed``
        status raises."""
        t       = period.label
        formulated = period.formulate(a_prior)
        n_a, m_t = formulated.qp.n_a, period.G.shape[0]

        res = self.backend.solve(formulated.qp, reuse=reuse, verbose=verbose)
        if res.status not in (SOLVED, SOLVED_INACCURATE):
            raise RuntimeError(
                f"Timestep {t!r}: {self.backend.name} status={res.raw_status}; halting "
                f"(no fallback). iterations={res.iterations}"
            )

        # Year-local persistence (REP §8.2): store only this period's solved values.
        # F_opt over cols_t, residuals/c_star over rows_t — no cross-year prior
        # placeholders.
        sol = formulated.read_back(res.x, res.objective)

        result = OptimResult(
            timestep       = t,
            F_opt          = sol.F,
            eps_opt        = sol.eps,
            c_star         = sol.c_star,
            residuals      = sol.residuals,
            objective      = sol.objective,
            iterations     = int(res.iterations),
            solve_time_s   = res.solve_time_s,
            solver_status  = res.status,
            convergence    = dict(res.info) if res.info else {},
            iter_history   = res.iter_history,
            cols_t         = period.cols,
            rows_t         = period.rows,
            a_prior        = formulated.a_prior,
            backend        = self.backend.name,
            backend_status = res.raw_status,
        )

        logger.info(
            "t=%s  status=%s (%s)  iters=%d  obj=%.4e  time=%.2fs  (per-t: %d cols × %d rows)",
            t, res.status, res.raw_status, res.iterations, result.objective,
            res.solve_time_s, n_a, m_t,
        )
        return result

    def objective_at(
        self,
        run:     ConstraintRun,
        t:       str,
        F:       np.ndarray,
        a_prior: Optional[np.ndarray] = None,
    ) -> dict:
        """Score a year-local posterior ``F`` (over ``run.edge_cols_by_t[t]``) under
        period ``t``'s QP, conditioned exactly as :meth:`_solve_period` conditions it
        (:meth:`PeriodQP.score`, which documents the keys of the result). ``a_prior``
        defaults to the cold seed; pass ``OptimResult.a_prior`` to score under a warm
        run's prior. Lets a sweep score each point's answer under the base chain's σ."""
        return PeriodQP(run, t, self.conditioning).score(F, a_prior)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def persist(
        self,
        run_id:     str,
        results:    dict[str, OptimResult],
        output_dir: Optional[str] = None,
        const_run_id: Optional[str] = None,
        label:      str = "",
        stage_config: Optional[dict] = None,
    ) -> str:
        """Delegate to :class:`OptimRunRegistry`.

        The first positional argument (``run_id``) is the *upstream*
        ``const_run_id`` (kept for backwards-compatible call signature).
        ``output_dir`` overrides the solver's own ``self._opt_registry``
        target — useful for tests pinning to a tmpdir. The newly minted
        *output* id is returned and starts with ``opt_``.

        ``stage_config`` records how the solve was configured. ``prior_mode``
        in particular is not recoverable from the artifacts, so a run that
        omits it cannot be compared to another on that axis (Round P, G5); it
        defaults to this solver's own ``prior_mode`` when the caller passes
        nothing. How the last ``solve_all`` ran — ``n_workers`` (threads
        used), ``qp_variables``, the ``backend`` and its ``backend_settings`` (and, from
        a backend that has them, ``max_threads`` and ``direct_solve_method``) — is
        added to it, and its wall-clock lands in ``stage_summary.solve_wall_s``.
        """
        stage_config = ({"prior_mode": self.prior_mode}
                        if stage_config is None else stage_config)
        stage_config = {**stage_config, **self._solve_config}
        const_id = const_run_id or run_id
        registry = OptimRunRegistry(output_dir) if output_dir else self._opt_registry
        opt_run_id = registry.register(
            results,
            parents = {
                "inputs":   dict(self._solve_inputs),
                "upstream": {"const_run_id": const_id},
            },
            stage_config  = stage_config,
            stage_summary = dict(self._solve_summary) or None,
            label = label,
        )
        logger.info("OptimRun '%s' persisted to %s",
                    opt_run_id, registry.storage_dir)
        return opt_run_id
