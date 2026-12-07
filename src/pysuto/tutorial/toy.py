"""
toy.py
======
The **toy case**: the case declaration and the runner of a small synthetic case of
the fictional metal **orium**, the part a case of your own copies. The generator (the
planted truth, the three synthetic feeds, the planted defect) is
:mod:`pysuto.tutorial.toy_world`; the scoring against the truth and the exercise hooks
are :mod:`pysuto.tutorial.toy_score`.

:data:`CASE` declares the knobs, the cascade, the terminal imputers and the builders;
:class:`ToyRun` runs its six stages into a run tree the caller chooses.

Stage 2 runs the reference case's cascade order, ``trade → network → conc``. The
per-pair Milling recovery relation is closed by the network (``network_backward``,
from the Bureau's concentrate output), so a per-pair ``eff`` fill after the network
would write no edge here, as none did in the reference case (where it was dropped):
it is not registered.

Limitations, stated once
------------------------
* **Its own labels** (ADR 0034). The toy declares ``Gross`` and ``Content`` as its
  valuations and ``Raw``, ``Sec`` and ``Demand`` as its boundary subs, bound to the
  framework's roles in ``ACC_SPEC`` (a ``role`` on each ``SB`` sector and each valuation);
  they are defined once, beside ``ACC_SPEC``, and none of the reference case's labels
  appears here.
* **Non-negativity rows, no other hard band** (ADR 0039). ``FlowBoundsBuilder`` is
  registered, so every unsigned edge carries ``-a ≤ 0``; no ``RatioBoundBuilder`` is
  (the pooled recovery bands belong to the reference case). Stage 4 runs an interior
  point, and Stage 5 reads the active set as it does on the reference case (ADR 0044):
  a flow held at its bound has
  ``σ_a* = 0``. A posterior flow is negative only on the signed stock change
  (``Metal → Stock``, a draw-down), whose structural ``l`` is below zero and carries no
  row. :meth:`pysuto.diag.truth.TruthDiag.covered` counts an edge held at its bound as
  covered when ``a*`` matches the truth within the solve tolerance.
* **A closed world.** No ``ROW`` region, so the ROW pedigree penalty never fires.
* **One fixed seed.** This module is ``src/``'s exception to "no RNG" (CLAUDE.md): the
  truth's year-to-year wiggle and the feeds' noise come from ``np.random.default_rng``.
  Stage 1 records the seed in every feed run's sidecar; :func:`scoreboard` reads it back.

Public API
----------
``CASE`` — the toy as a :class:`pysuto.case.CaseSpec`: the pipeline steps run it
with ``--case toy --data-dir <run_root>``; ``ToyImp``, ``ToyConst`` — its sections.
:class:`ToyRun` — a chain in a run tree (a data dir with ``input/{acc, params}`` and
``proc/{acc, feed/registry, imp, const, opt, uncprop, psut}``) under a registry label and
a case: ``stage1`` … ``stage6`` run the stages and return their run ids, ``variant``
makes an experiment's run of the same tree, ``latest`` finds a stage's latest run of its
label. Stages 2 and 3 are the generic ``pysuto.stages`` bodies.
:func:`latest_run_id`, :func:`upstream_run_id` — the registry lookups the runner and the
scoring share.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from pysuto.acc import AccountingStructure
from pysuto.case import CascadeStep, CaseSpec, ConstSection, FillEntry, ImpSection
from pysuto.constraints import (
    FlowBoundsBuilder,
    MassBalanceBuilder,
    RatioConstraintBuilder,
)
from pysuto.impute import (
    FlatPriorImputer,
    NetworkImputer,
    TimeImputer,
)
from pysuto.input_registry import InputRegistries
from pysuto.logging import get_logger
from pysuto.psut import PSUT
from pysuto.relation.sources import trade_scope
from pysuto.registry import (
    ConstraintRunRegistry,
    DataFeedRegistry,
    ImputationRunRegistry,
    OptimRunRegistry,
    PsutRunRegistry,
    UncPropRunRegistry,
    stage_locked,
    stage_timer,
)
from pysuto.clarabel_backend import ClarabelBackend
from pysuto.diag.psut import write_sankey
from pysuto.solver import Solver
from pysuto.stages import run_const, run_imp
from pysuto.tutorial.toy_world import (
    ACC_ID, CONTENT, FEED_IDS, SEED, SyntheticFeed, load_acc,
    register_synthetic_feed, run_stage1, run_tree)
from pysuto.uncprop import KalmanUncProp

_log = get_logger("pysuto.tutorial.toy")

PathLike = Union[str, os.PathLike]


# =============================================================================
# The six stages
# =============================================================================
# The case (#124): Stages 2 and 3 are the generic ``pysuto.stages`` bodies over ``CASE``;
# the knobs mirror the copper case's unless a comment says why the toy departs from them.

@dataclass(frozen=True)
class ToyImp(ImpSection):
    """The toy's Stage 2 section: the library's knob names at the toy's values.

    A frozen :class:`~pysuto.case.ImpSection`; the Stage 2 knobs are its upper-case
    fields.

    Parameters
    ----------
    cascade : tuple
        The fixpoint group's entries, in declaration order.
    terminal : callable
        ``terminal(ctx)`` returns the terminal imputers, run once after the cascade.
    pre_impute, post_impute : callable, optional
        Hooks that run after aggregation and after the imputation.
    extra_config : callable, optional
        ``extra_config(ctx)`` returns what the imp sidecar records beyond the knobs.
    diag_year : str, optional
        The year of the Stage 2 diagnostics.
    CASCADE_ORDER : tuple
        The order the cascade entries run in.
    CASCADE_MAX_ITER : int
        The cap on the group's passes.
    MIN_FLOW_KT : float
        The coverage threshold of the feed collector, in kt.
    P_PROP : float
        The Lp exponent.
    Q_REG : float
        The knee of the backward branch of the network and parametric fills.
    ALPHA_MIN_REG : float
        The sensitivity floor of the inverse multiplier.
    FLAT_SIGMA_HIGH : float
        The σ of the noisy-zero flat prior and of the stripping fill.
    TIME_WINDOW, TIME_MIN_OBS : int
        The window of the time imputer and the observations it needs.
    TIME_GAP_INFLATION : float
        The σ inflation per year of gap.
    TIME_METHOD : str
        The time imputer's method.
    TIME_INTERPOLATE_ONLY : bool
        Fill only between observations.
    NETWORK_CV_CAP : float
        The cap on the network fill's CV.
    stock_sectors : tuple
        The sectors the network never writes.
    """

    RECORDS = {"TIME_WINDOW": "time.window", "TIME_MIN_OBS": "time.min_obs",
               "TIME_GAP_INFLATION": "time.gap_inflation", "TIME_METHOD": "time.method",
               "TIME_INTERPOLATE_ONLY": "time.interpolate_only"}

    P_PROP:          float = 1.3       # Lp exponent, every stage
    Q_REG:           float = 3.0       # Network/parametric-fill backward-branch knee
    ALPHA_MIN_REG:   float = 0.05      # inverse-multiplier sensitivity floor
    FLAT_SIGMA_HIGH: float = 1.0e6     # noisy-zero flat prior σ; the waste-rock fill's σ
                                       # (ADR 0038)
    # Copper's cascade order (see the module docstring).
    CASCADE_ORDER:   tuple = ("trade", "network", "conc")
    CASCADE_MAX_ITER:      int   = 10
    TIME_WINDOW:           int   = 3
    TIME_MIN_OBS:          int   = 2
    TIME_GAP_INFLATION:    float = 1.05
    TIME_METHOD:           str   = "linear"
    TIME_INTERPOLATE_ONLY: bool  = True
    NETWORK_CV_CAP:        float = 1.5     # the cv_cap=1.5 literal of copper's call
    stock_sectors:         tuple = ("Stock",)   # never written by the network (ADR 0040)


@dataclass(frozen=True)
class ToyConst(ConstSection):
    """The toy's Stage 3 section: the library's knob names at the toy's values.

    A frozen :class:`~pysuto.case.ConstSection`; the Stage 3 knobs are its upper-case
    fields.

    Parameters
    ----------
    builders : callable
        ``builders(ctx)`` returns the constraint builders in registration order.
    nodata_anchor_exempt : callable, optional
        Returns the per-edge exemption from the no-data σ anchor.
    extra_config : callable, optional
        Returns what the const sidecar records beyond the knobs.
    diag_year : str, optional
        The year of the Stage 3 diagnostics.
    P_PROP : float
        The Lp exponent.
    SIGMA_A_CV_MIN, SIGMA_C_CV_MIN : float
        The CV floors of σ_a and σ_c.
    SIGMA_A_ABS_FLOOR, SIGMA_C_ABS_FLOOR : float
        The absolute floors of σ_a and σ_c.
    PRIOR_BOX_K : float
        The width of the prior box; ``None`` sets none.
    NODATA_ANCHOR_CV : float
        The CV of the no-data anchor.
    NODATA_ANCHOR_EXCLUDE : tuple
        The sectors spared from the no-data anchor.
    PIN_FLAT_PRIOR_ZEROS : bool
        Pin the zeros of a flat prior.
    PIN_EXCLUDE_SECTORS : tuple
        The sectors the pin spares.
    DIAG_PLOT : bool
        Render the Stage 3 diagnostics.
    RATIO_SIGMA_REL_FLOOR : float
        The relative σ floor of the ratio rows.
    RATIO_SCALE_ABS_FLOOR : float
        The flow-space scale floor of the ratio rows, in kt.
    """

    P_PROP:            float = 1.3
    SIGMA_A_CV_MIN:    float = 0.001
    SIGMA_A_ABS_FLOOR: float = 1.0e-6
    SIGMA_C_CV_MIN:    float = 0.01
    SIGMA_C_ABS_FLOOR: float = 1.0e-3
    PRIOR_BOX_K:       Optional[float] = None
    NODATA_ANCHOR_CV:  float = 0.05
    # Copper spares its extraction chain from the no-data anchor where a grade row sets
    # its magnitude (ADR 0013 am. 3). The toy's only no-data edges are Portua's mine-less
    # chain and the concentrate legs no feed reports, none of which a relation sets: none
    # is spared.
    NODATA_ANCHOR_EXCLUDE: tuple = ()
    PIN_FLAT_PRIOR_ZEROS:  bool  = False
    PIN_EXCLUDE_SECTORS:   tuple = ()
    DIAG_PLOT:             bool  = False
    # Ratio rows' flow-space scale floor. Copper's 100 kt would swamp the toy, whose
    # content edges are 0.1–10 kt Content; the builder's default 1 kt is used.
    RATIO_SIGMA_REL_FLOOR: float = 0.02
    RATIO_SCALE_ABS_FLOOR: float = 1.0


# Solver: the ADR 0039 tolerances of ``pysuto.stages``, the cold prior.
TOL_FEAS, TOL_GAP_REL, TOL_GAP_ABS = 1e-8, 1e-8, 1e-8
REDUCED_TOL_FEAS, REDUCED_TOL_GAP_REL, REDUCED_TOL_GAP_ABS = 1e-6, 1e-4, 10.0
MAX_ITER     = 2000
# The solver's own default, not the copper driver's "defects" (#33). Solving for the
# defects subtracts G·a_prior from c first, and with one prior of ≈ 2·10⁴ kt among values
# of 1–10³ kt that costs digits: on the seed-59 chain without non-negativity rows the
# largest hard-row residual is 9.1e-11 kt under "defects" and 4.5e-13 kt under "flows",
# for the same a*. ``CASE.driver_knobs`` hands it to ``python -m pysuto opt --case toy``.
QP_VARIABLES = "flows"
ALPHA        = 0.05         # Stage 5: (1 − α) intervals
BIND_TOL     = 1e-6
RANK_TOL     = 1e-10
LABEL        = "toy"        # every run's registry label; latest_run_id selects by it


def _params_csv(ctx, param_id: str) -> str:
    """The path of the registered ``param_id`` CSV; the run records the entry."""
    ctx.param_refs.append(ctx.inputs.params.entry(param_id))
    return str(ctx.inputs.params.resolve(param_id) / "params.csv")


def build_network(ctx) -> NetworkImputer:
    """The toy's network step: recipe closure on the eff, conc and stripping_ratio params."""
    spec = ctx.case.imp
    return NetworkImputer(eff_csv=ctx.use_params("eff"), conc_csv=ctx.use_params("conc"),
                          stripping_ratio_csv=ctx.use_params("stripping_ratio"),
                          stripping_sigma=spec.FLAT_SIGMA_HIGH, p=spec.P_PROP,
                          q=spec.Q_REG, alpha_min=spec.ALPHA_MIN_REG,
                          cv_cap=spec.NETWORK_CV_CAP, id="network",
                          stock_sectors=spec.stock_sectors)


# Copper's cascade at the toy's scale: the trade fill, the network, the conc fill.
CASCADE = (
    FillEntry("trade", "conc", "forward", sigma_rule="trade", twin=True,
              scope=trade_scope),
    CascadeStep("network", build_network),
    FillEntry("conc", "conc", "both"),
)


def terminal(ctx) -> list:
    """The toy's terminal imputers: the ``TimeImputer`` and the ``FlatPriorImputer``."""
    spec, acc = ctx.case.imp, ctx.acc
    return [
        TimeImputer(window=spec.TIME_WINDOW, method=spec.TIME_METHOD,
                    min_obs=spec.TIME_MIN_OBS, gap_inflation=spec.TIME_GAP_INFLATION,
                    interpolate_only=spec.TIME_INTERPOLATE_ONLY, p=spec.P_PROP,
                    id="time_interp"),
        FlatPriorImputer(acc_struct=acc, mode="noisy_zero", sigma_high=spec.FLAT_SIGMA_HIGH,
                         p=spec.P_PROP, id="flat_prior"),
    ]


def imp_extra_config(ctx) -> dict:
    """What the imp sidecar records beyond the section's knobs."""
    return {"stock_sectors": list(ctx.case.imp.stock_sectors)}


def builders(ctx) -> list:
    """The toy's constraint builders: hard mass balances (``massbal_scope``), soft
    ``conc`` and ``eff`` ratio rows, the hard stripping ratio and the reference case's
    non-negativity rows (``FlowBoundsBuilder``, ADR 0039); no scale totals, no
    ``RatioBoundBuilder``."""
    spec, acc = ctx.case.const, ctx.acc
    # No scale totals (decided 2026-11-16). #59's ``from_acc_struct`` sum rows restated
    # the hard Flow balances (largest |z| 5.3e-13) and did nothing. Copper's
    # prior-anchored totals (``from_mask_anchor`` at 1 %, ADR 0006) were tried on the
    # seed-59 chain: they restate every prior at 1 %, an erroneous one too, so a
    # Concentrate usetotout row became the top soft residual (z -58.6) and coverage fell
    # 0.936 -> 0.674. They appear only in the tutorial's ``08_break_it``.
    out = [MassBalanceBuilder(mask="massbal_scope")]
    for pid, hard in (("conc", False), ("eff", False), ("stripping_ratio", True)):
        out.append(RatioConstraintBuilder.from_csv(
            _params_csv(ctx, pid), acc_struct=acc,
            sigma_rel_floor=spec.RATIO_SIGMA_REL_FLOOR,
            scale_abs_floor=spec.RATIO_SCALE_ABS_FLOOR, hard=hard))
    out.append(FlowBoundsBuilder())
    return out


def const_extra_config(ctx) -> dict:
    """What the const sidecar records beyond the section's knobs: the toy's fixed
    builder choices."""
    return {"massbal_mask": "massbal_scope", "stripping_ratio_hard": True,
            "hard_bands": True}


CASE = CaseSpec(
    id     = "toy",
    acc_id = ACC_ID,
    imp    = ToyImp(cascade=CASCADE, terminal=terminal, extra_config=imp_extra_config),
    const  = ToyConst(builders=builders, extra_config=const_extra_config),
    driver_knobs = {"opt": {"QP_VARIABLES": QP_VARIABLES}},
    stage1 = lambda data_dir: ToyRun(data_dir).stage1(),     # defined below
)
def latest_run_id(registry, label: str = LABEL) -> str:
    """Return the latest run id of ``registry`` labelled ``label``.

    This is the module's one rule for "the latest run", read off the registry's own
    ``latest_by_label``.

    Parameters
    ----------
    registry : object
        A run registry of the tree.
    label : str, default ``LABEL``
        The registry label.

    Returns
    -------
    str
        The run id.

    Raises
    ------
    KeyError
        If no run carries the label.
    """
    try:
        return registry.latest_by_label(label).run_id
    except KeyError:
        raise KeyError(f"no {label!r} run registered in {registry.storage_dir}; "
                       f"run the stage first") from None

def upstream_run_id(sidecar: dict, key: str) -> str:
    """Return the upstream run a sidecar names under ``key``.

    Parameters
    ----------
    sidecar : dict
        A run's sidecar.
    key : str
        The ``parents.upstream`` key, such as ``"const_run_id"``.

    Returns
    -------
    str
        The run id.

    Raises
    ------
    KeyError
        If the sidecar names no such upstream run.
    """
    value = sidecar.get("parents", {}).get("upstream", {}).get(key)
    if not value:
        raise KeyError(f"sidecar of {sidecar.get('run_id')!r} names no upstream {key!r}")
    return value


def _locked(name: str):
    """The stage lock of the run tree's ``proc``, held for the whole stage call; worn
    above ``stage_timer``, so a refused call times nothing."""
    return stage_locked(name, lambda args: str(args["self"].root / "proc"))


@dataclass(frozen=True)
class ToyRun:
    """One toy chain in a run tree.

    It holds where the tree lives, which case it runs and under which registry label its
    runs are stored. ``ToyRun(root)`` is the core chain (label ``LABEL``, case
    :data:`CASE`). :meth:`variant` returns a value for an experiment: the same tree, its
    own label (and case), so that :meth:`latest` of the core chain never selects an
    experiment's run (``latest_by_label``). Nothing global is written; two variants may
    be live together.

    Parameters
    ----------
    root : str or path-like
        The run tree: a data dir with ``input/{acc, params}`` and ``proc/``.
    case : CaseSpec, optional
        The case the chain runs; :data:`CASE` by default.
    label : str, default ``LABEL``
        The registry label of the chain's runs.
    """

    root:  PathLike
    case:  CaseSpec = field(default_factory=lambda: CASE)   # CaseSpec is unhashable
    label: str      = LABEL

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    @property
    def tree(self) -> "dict[str, Path]":
        """The run tree's directories (``run_tree``)."""
        return run_tree(self.root)

    @property
    def acc(self) -> AccountingStructure:
        """The tree's accounting structure."""
        return load_acc(self.tree)

    def variant(self, label: str, case: Optional[CaseSpec] = None) -> "ToyRun":
        """Return the same tree under another registry label.

        Parameters
        ----------
        label : str
            The experiment's label; the core label raises ``ValueError``.
        case : CaseSpec, optional
            Another case; this run's case when ``None``.

        Returns
        -------
        ToyRun
            The experiment's run value.
        """
        if label == LABEL:
            raise ValueError(f"an experiment must not use the core label {LABEL!r}")
        return ToyRun(self.root, self.case if case is None else case, label)

    def latest(self, stage: str) -> str:
        """Return the latest run of a stage under this run's label.

        Parameters
        ----------
        stage : str
            ``imp``, ``const``, ``opt``, ``uncprop`` or ``psut``.

        Returns
        -------
        str
            The run id.
        """
        return latest_run_id(_REGISTRIES[stage](str(self.tree[stage])), self.label)

    def feed_run_ids(self, imp_run_id: str) -> "dict[str, str]":
        """Return the feed runs an imp run aggregated, by feed id.

        The feed id is the label the feed was registered under.

        Parameters
        ----------
        imp_run_id : str
            An imp run of the tree.

        Returns
        -------
        dict
            ``{feed id: feed run id}``.
        """
        tree  = self.tree
        feeds = DataFeedRegistry(odir=str(tree["feed"]))
        feeds.load_index()
        sidecar = ImputationRunRegistry(str(tree["imp"])).load_sidecar(imp_run_id)
        return {feeds.load_sidecar(r)["label"]: r
                for r in upstream_run_id(sidecar, "feed_run_ids")}

    def register_feed(self, feed: SyntheticFeed, label: str, seed: int = SEED) -> str:
        """Run Stage 1 for one synthetic feed under a registry label.

        A feed registered as ``"customs"`` becomes the latest Customs feed of the core
        chapters.

        Parameters
        ----------
        feed : SyntheticFeed
            The feed to register.
        label : str
            The registry label.
        seed : int, default ``SEED``
            The seed recorded in the feed run's sidecar.

        Returns
        -------
        str
            The feed run id.
        """
        tree      = self.tree
        acc_entry = InputRegistries.initialize(root=str(tree["input"])).acc.entry(ACC_ID)
        registry  = DataFeedRegistry(odir=str(tree["feed"]))
        registry.load_index()
        entry, _ = register_synthetic_feed(feed, load_acc(tree), acc_entry, registry,
                                           label, seed, self.case.imp.P_PROP)
        return entry.run_id

    def const_of(self, opt_run_id: str):
        """Return the loaded const run an opt run solved.

        Parameters
        ----------
        opt_run_id : str
            An opt run of the tree; its sidecar names the const run.

        Returns
        -------
        ConstraintRun
            The loaded const run.
        """
        tree = self.tree
        sidecar = OptimRunRegistry(str(tree["opt"])).load_sidecar(opt_run_id)
        return ConstraintRunRegistry(str(tree["const"])).load(
            upstream_run_id(sidecar, "const_run_id"))

    @_locked("feed")
    def stage1(self, seed: int = SEED, coproduct: bool = False,
               nomine: bool = False) -> "dict[str, str]":
        """Run Stage 1 at the case's Lp exponent, through ``toy_world.run_stage1``.

        The core chain only: a variant would write the core's feeds, so it raises
        :class:`ValueError`.

        Parameters
        ----------
        seed : int, default ``SEED``
            The seed of the truth and the feeds.
        coproduct : bool, default ``False``
            Build the variant with a co-product.
        nomine : bool, default ``False``
            Build the variant without Portua's mine chain.

        Returns
        -------
        dict
            ``{feed id: feed run id}``.
        """
        if self.label != LABEL:
            raise ValueError(f"stage 1 writes the core feeds, not those of "
                             f"{self.label!r}; register a variant's feed with "
                             f"register_feed")
        return run_stage1(self.root, self.case.imp.P_PROP, seed, coproduct, nomine)

    def stage2(self, feed_run_ids: Optional[dict] = None) -> str:
        """Run Stage 2: collect and aggregate the feeds, then impute every edge.

        This is :func:`pysuto.stages.run_imp` over ``case``: the cascade (to a fixpoint)
        ``trade → network → conc``, then the terminal ``TimeImputer`` and
        ``FlatPriorImputer``; see ``ToyImp.CASCADE_ORDER``.

        Parameters
        ----------
        feed_run_ids : dict, optional
            The feed runs to use; the latest run of each feed when ``None``.

        Returns
        -------
        str
            The imp run id.
        """
        keys = list(feed_run_ids.values()) if feed_run_ids else list(FEED_IDS)
        return run_imp(self.case, keys, self.label, data_dir=str(self.root), logger=_log,
                       strict_scope=True)

    def stage3(self, imp_run_id: Optional[str] = None) -> str:
        """Run Stage 3: the case's builders, :func:`pysuto.stages.run_const`.

        Parameters
        ----------
        imp_run_id : str, optional
            The imp run to build on; the latest one when ``None``.

        Returns
        -------
        str
            The const run id.
        """
        imp_run_id = imp_run_id or self.latest("imp")
        return run_const(self.case, imp_run_id, self.label, data_dir=str(self.root),
                         logger=_log)

    @_locked("opt")
    @stage_timer()
    def stage4(self, const_run_id: Optional[str] = None) -> str:
        """Run Stage 4: one QP per year from the cold prior, solved by Clarabel.

        The tolerances are those of ADR 0039.

        Parameters
        ----------
        const_run_id : str, optional
            The const run to solve; the latest one when ``None``.

        Returns
        -------
        str
            The opt run id.
        """
        tree = self.tree
        const_run_id = const_run_id or self.latest("const")
        # The worker count is the driver's own, from the case's knobs: a serial run
        # reuses the factorisation across years and stops at another point of the gap
        # tolerance (up to 3e-2 kt on an edge), so both paths must take the same one.
        backend = ClarabelBackend(
            tol_feas            = TOL_FEAS,
            tol_gap_rel         = TOL_GAP_REL,
            tol_gap_abs         = TOL_GAP_ABS,
            reduced_tol_feas    = REDUCED_TOL_FEAS,
            reduced_tol_gap_rel = REDUCED_TOL_GAP_REL,
            reduced_tol_gap_abs = REDUCED_TOL_GAP_ABS,
            max_iter            = MAX_ITER,
        )
        solver = Solver(
            backend,
            const_dir           = str(tree["const"]),
            opt_dir             = str(tree["opt"]),
            acc_dir             = str(tree["acc"]),
            verbose_first_solve = False,
            prior_mode          = "cold",
            n_workers           = self.case.knobs_for("opt").N_WORKERS,
            qp_variables        = QP_VARIABLES,
        )
        results = solver.solve_all(const_run_id, feasibility_check="all")
        run_id  = solver.persist(
            const_run_id, results, const_run_id=const_run_id, label=self.label,
            stage_config={"prior_mode": "cold", "max_iter": MAX_ITER,
                          "tol_feas": TOL_FEAS,
                          "tol_gap_rel": TOL_GAP_REL, "tol_gap_abs": TOL_GAP_ABS,
                          "reduced_tol_feas": REDUCED_TOL_FEAS,
                          "reduced_tol_gap_rel": REDUCED_TOL_GAP_REL,
                          "reduced_tol_gap_abs": REDUCED_TOL_GAP_ABS,
                          "feasibility_check": "all", "case": self.case.ref()})
        _log.info("stage 4: %s (%s)", run_id,
                  ", ".join(f"{t} {r.solver_status}" for t, r in results.items()))
        return run_id

    @_locked("uncprop")
    @stage_timer()
    def stage5(self, opt_run_id: Optional[str] = None) -> str:
        """Run Stage 5: the posterior σ and the (1 − α) interval of every edge.

        The propagation runs at the QP's active set (``KalmanUncProp``, α = 0.05).

        Parameters
        ----------
        opt_run_id : str, optional
            The opt run to propagate; the latest one when ``None``.

        Returns
        -------
        str
            The uncprop run id.
        """
        tree = self.tree
        opt_run_id = opt_run_id or self.latest("opt")
        prop = KalmanUncProp(opt_dir=str(tree["opt"]), const_dir=str(tree["const"]),
                             uncprop_dir=str(tree["uncprop"]), bind_tol=BIND_TOL,
                             rank_tol=RANK_TOL)
        result = prop.compute(opt_run_id, alpha=ALPHA)
        run_id = prop.persist(result, opt_run_id, label=self.label, case=self.case.ref())
        _log.info("stage 5: %s", run_id)
        return run_id

    @_locked("psut")
    @stage_timer()
    def stage6(self, opt_run_id: Optional[str] = None, png: bool = True) -> str:
        """Run Stage 6: persist the tidy PSUT of the opt run.

        The stage also builds the market-share PIOT up to ``L`` (derived, never
        persisted) and writes the supply-use Sankey of the latest year in the content
        valuation as ``sankey_supply_use_<year>_<CONTENT>.png`` beside the PSUT run
        (Plotly, kaleido).

        Parameters
        ----------
        opt_run_id : str, optional
            The opt run to tabulate; the latest one when ``None``.
        png : bool, default ``True``
            Write the Sankey PNG.

        Returns
        -------
        str
            The psut run id.
        """
        tree = self.tree
        opt_run_id = opt_run_id or self.latest("opt")
        psut = PSUT.from_opt_run(opt_run_id, data_dir=str(self.root), primary=CONTENT)
        run_id = PsutRunRegistry(str(tree["psut"])).register(
            psut,
            parents = {"inputs":   {"acc": psut.acc_ref},
                       "upstream": {"opt_run_id": opt_run_id,
                                    "const_run_id": psut.const_run_id}},
            stage_config = {"primary": psut.primary, "case": self.case.ref()},
            label   = self.label,
        )
        period = psut.latest()
        piot   = psut.to_piot("market_share", level="L")
        _log.info("stage 6: %s; PIOT %s — Z %s, A %s, L %s", run_id, period,
                  piot.Z(period).shape, piot.A(period).shape, piot.L(period).shape)
        if png:
            stem = tree["psut"] / run_id / f"sankey_supply_use_{period}_{CONTENT}"
            write_sankey(psut, period, str(stem), html=False, strict_png=True)
        return run_id


_REGISTRIES = {"imp": ImputationRunRegistry, "const": ConstraintRunRegistry,
               "opt": OptimRunRegistry, "uncprop": UncPropRunRegistry,
               "psut": PsutRunRegistry}

