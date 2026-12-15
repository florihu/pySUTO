"""
stages.py
=========
The bodies of the stages as library functions over a :class:`pysuto.case.CaseSpec`
(GLOSSARY.md "Case").

* :func:`run_feed` — Stage 1: the case's hook, which builds the feed runs.
* :func:`run_imp` — Stage 2: collect the feeds, aggregate, impute with the case's
  cascade, register the imp run, draw its diagnostics.
* :func:`run_const` — Stage 3: assemble the constraint engine with the case's
  builders, run it over the acc's time range, persist the const run.
* :func:`run_opt` — Stage 4: solve the σ-weighted QP of a const run, persist the opt run,
  draw its diagnostics.
* :func:`run_uncprop` — Stage 5: the posterior σ and intervals of an opt run.
* :func:`run_psut` — Stage 6: the tidy PSUT of an opt run, optionally its Sankeys.

Every function holds the stage lock of ``<data_dir>/proc`` for its call. The command
``python -m pysuto <step>`` keeps the argument parsing, the log handler and the knob
protocol (:mod:`pysuto.steps`, the one table of the stages) and calls these functions
with the case object it resolved; each step of
``python -m pysuto run`` is the same command in a child process of its own
(:mod:`pysuto.pipeline`). The library never imports ``pysuto.tutorial``
(architecture.md). A case declares every value Stages 2 and 3 read as a field of its
section (:class:`pysuto.case.ImpSection`, :class:`pysuto.case.ConstSection`); Stages 4–6
read the fields of their :class:`pysuto.knobs.KnobSet` (:class:`~pysuto.knobs.OptKnobs`,
:class:`~pysuto.knobs.UncpropKnobs`, :class:`~pysuto.knobs.PsutKnobs`), which a case
replaces through ``CaseSpec.driver_knobs``. Every stage resolves its knobs with
:meth:`pysuto.case.CaseSpec.knobs_for` (ADR 0045: a knob is overridden at the command
boundary, by ``--set`` or by the ``overrides`` argument, which wins over the case).

The module is orchestration code, like the application's scripts: it imports ``diag``
at module level, which the data layer never does (architecture.md). The guard Stages 4–6
apply to the run they read, ``check_case``, lives in :mod:`pysuto.case`.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from pysuto import acc_store
from pysuto.acc import ALL_SPEC_KEYS, EDGE_UNIVERSE_ROLE_KEYS, check_feed_accs
from pysuto.acc_store import check_built_acc
from pysuto.case import Cascade, CaseContext, CaseSpec, check_case
from pysuto.clarabel_backend import ClarabelBackend
from pysuto.collector import FeedCollector
from pysuto.constraints import ConstraintEngine
from pysuto.diag import (AggDiagnostic, CoverageDiagnostic, ImpDiagnostic, SolverDiag,
                         StatsDiagnostic, UncPropDiag)
from pysuto.diag.psut import export_world_sankeys
from pysuto.impute import ImputationEngine
from pysuto.input_registry import InputRegistries, InputRegistry, input_pins
from pysuto.layout import DataLayout
from pysuto.logging import get_logger
from pysuto.optrun import OptRun
from pysuto.psut import PSUT
from pysuto.registry import (ConstraintRunRegistry, DataFeedRegistry,
                             ImputationRunRegistry, OptimRunRegistry, PsutRunRegistry,
                             stage_locked, stage_timer)
from pysuto.solver import Solver
from pysuto.uncprop import KalmanUncProp


def _locked(name: str):
    """The stage lock of ``<data_dir>/proc`` for the whole call: registries have no
    locking of their own, so a second live process is refused (:class:`LockHeld`) and the
    processes the stage starts join the hold. Every ``run_*`` wears it, above
    ``stage_timer``: a refused call then times nothing."""
    return stage_locked(name, lambda args: DataLayout(args["data_dir"]).proc)


@_locked("feed")
def run_feed(case: CaseSpec, upstream=None, label: str = "", *,
             data_dir: str = "data") -> str:
    """Run the case's Stage 1 hook and return the feed run ids it registered.

    Parameters
    ----------
    case : CaseSpec
        The case whose ``stage1`` hook builds the feeds.
    upstream : object, optional
        Unused: the hook reads no run.
    label : str, default ""
        Unused: the hook labels its own runs.
    data_dir : str, default "data"
        The data directory the hook builds in.

    Returns
    -------
    str
        The feed run ids, one per line.
    """
    return "\n".join(case.stage1(data_dir).values())


@_locked("imp")
@stage_timer()
def run_imp(case: CaseSpec, feed_ids: list, label: str,
            overrides: Optional[dict] = None, *, data_dir: str = "data",
            imp_dir: Optional[str] = None, pin_inputs_from: Optional[str] = None,
            logger: Optional[logging.Logger] = None,
            strict_scope: bool = False) -> str:
    """Run Stage 2 of ``case`` on ``feed_ids`` and return the imp run id.

    The run builds from the case's Stage 2 section on the acc ``case.acc_id``.
    ``overrides`` replaces its knobs and is recorded in the sidecar.

    Parameters
    ----------
    case : CaseSpec
        The case that declares the Stage 2 section.
    feed_ids : list of str
        The feed run ids to collect.
    label : str
        The label of the run in the registry.
    overrides : dict, optional
        ``{KNOB: value}`` that replaces knobs of the section (``--set``).
    data_dir : str, default "data"
        The directory that holds ``proc/`` and ``input/``.
    imp_dir : str, optional
        Where the run is written; None takes ``<data_dir>/proc/imp``.
    pin_inputs_from : str, optional
        An imp run of ``<data_dir>/proc/imp`` whose recorded input versions this run uses.
    logger : logging.Logger, optional
        The logger of the run; None takes the module logger.
    strict_scope : bool, default False
        If True, an imputer write outside its writer scope raises
        :class:`~pysuto.impute.ScopeError`; otherwise it is logged and dropped.

    Returns
    -------
    str
        The imp run id.
    """
    case   = case.with_knobs("imp", overrides or {})
    spec   = case.imp
    spec.validate()
    logger = logger or get_logger("stages")
    acc_id = case.acc_id
    layout       = DataLayout(data_dir)
    acc_dir      = layout.stage_dir("acc")
    registry_dir = layout.feed_registry
    if imp_dir is None:
        imp_dir = layout.stage_dir("imp")
    feed_keys = list(feed_ids)

    # ── 0  Initialise input registries (scan-and-bump) ────────────────────────
    pins = None
    if pin_inputs_from is not None:
        ref_sidecar = (ImputationRunRegistry(storage_dir=layout.stage_dir("imp"))
                       .load_sidecar(pin_inputs_from))
        pins = input_pins(ref_sidecar, acc_id)
        logger.info("0  Input versions pinned from %s: %s", pin_inputs_from, pins)
    inputs = InputRegistries.initialize(root=layout.input, pins=pins)
    acc_entry = inputs.acc.entry(acc_id)
    logger.info("0  Input acc: %s v%d (code=%s)",
                acc_entry["id"], acc_entry["version"], acc_entry["code"])

    # ── A  Load infrastructure ────────────────────────────────────────────────
    # A pinned acc version is verifiable only against a structure with a build record.
    check_built_acc(acc_dir, acc_entry, inputs.acc, ALL_SPEC_KEYS,
                    require_record=pins is not None)
    logger.info("A  Loading AccountingStructure '%s' from %s", acc_id, acc_dir)
    acc = acc_store.load(id=acc_id, storage_dir=acc_dir)

    logger.info("A  Loading DataFeedRegistry from %s", registry_dir)
    registry = DataFeedRegistry(odir=registry_dir)
    registry.load_index()

    # ── B  Collect and aggregate ──────────────────────────────────────────────
    logger.info("B  Collecting feeds: %s (p=%.2f)", feed_keys, spec.P_PROP)
    collector  = FeedCollector(registry=registry, acc_struct=acc,
                               min_flow_kt=spec.MIN_FLOW_KT)
    collector.select(feed_keys)
    feed_run_ids = [s["feed_run_id"] for s in collector.selected]
    logger.info("B  Resolved feed_run_ids: %s", feed_run_ids)
    check_feed_accs({r: registry.load_sidecar(r) for r in feed_run_ids},
                    inputs.acc, acc_entry)
    agg_result = collector.aggregate(p=spec.P_PROP)
    logger.info(
        "B  Aggregation done: %d covered / %d total edges",
        agg_result.n_covered, agg_result.n_edges,
    )

    ctx = CaseContext(case=case, acc=acc, inputs=inputs, data_dir=data_dir,
                      agg_result=agg_result, logger=logger)
    if spec.pre_impute is not None:
        spec.pre_impute(ctx)

    # Snapshot post-aggregation distributions BEFORE imputation mutates them.
    # The distribution panels focus on one year (agg_root_by_year stays all-year).
    diag_year = spec.diag_year or str(acc.time_range[0])
    agg_diag = AggDiagnostic(agg_result, acc_struct=acc, label=label, year=diag_year)
    agg_diag.summary()

    # ── C  Imputation pipeline ────────────────────────────────────────────────
    # The case's cascade (spec.imputers): its entries as a fixpoint group in
    # CASCADE_ORDER, then each terminal imputer, registered in the order listed.
    logger.info("C  Building imputation engine")
    engine = ImputationEngine(acc_struct=acc, strict_scope=strict_scope, p=spec.P_PROP)

    for item in spec.imputers(ctx):
        if isinstance(item, Cascade):
            engine.register_cascade(item.imputers, max_iter=item.max_iter)
        else:
            engine.register(item)

    logger.info("C  Running imputation engine")
    agg_result = engine.run(agg_result)
    _meta_df    = agg_result.imputation_metadata.as_dataframe()
    _passes     = _meta_df["pass"].dropna()
    passes_run  = int(_passes.max()) if not _passes.empty else 0
    logger.info("C  Imputation done: %d log entries, cascade ran %d pass(es)",
                len(agg_result.imputation_log), passes_run)

    ctx.agg_result = agg_result
    if spec.post_impute is not None:
        spec.post_impute(ctx)

    # ── D  Register run ───────────────────────────────────────────────────────
    logger.info("D  Registering imputation run in %s", imp_dir)
    imp_registry = ImputationRunRegistry(storage_dir=imp_dir)
    parents = {
        "inputs": {
            "acc":    acc_entry,
            "params": ctx.param_refs,
        },
        "upstream": {"feed_run_ids": feed_run_ids},
    }
    stage_config = spec.stage_config(ctx)
    stage_config.update({
        "input_pins": (None if pins is None
                       else {"from": pin_inputs_from, "versions": pins}),
        "overrides":  dict(overrides or {}),
        "case":       case.describe("imp"),
    })
    run_id = imp_registry.register(
        agg_result,
        label         = label,
        parents       = parents,
        stage_summary = {"cascade_passes_run": passes_run},
        stage_config  = stage_config,
    )
    run_dir = os.path.join(imp_dir, run_id)
    logger.info("D  Registered run_id=%s  label=%s → %s", run_id, label, run_dir)

    # ── E  Diagnostics ────────────────────────────────────────────────────────
    logger.info("E  Running diagnostics")
    diag_dir = os.path.join(run_dir, "diag")
    os.makedirs(diag_dir, exist_ok=True)
    for name, report in ctx.reports.items():      # the case's screens
        report.to_csv(os.path.join(diag_dir, f"{name}.csv"), index=False)
    agg_diag.plot(odir=diag_dir, show=False)
    diag = ImpDiagnostic(agg_result, acc_struct=acc, label=run_id, year=diag_year)
    diag.plot(odir=diag_dir, show=False)
    diag.summary()
    CoverageDiagnostic(agg_result, acc_struct=acc, year=diag_year).write(diag_dir)
    StatsDiagnostic(agg_result, acc_struct=acc, year=diag_year).write(diag_dir)

    return run_id


@_locked("const")
@stage_timer()
def run_const(case: CaseSpec, imp_run_id: str, label: str,
              overrides: Optional[dict] = None, *, data_dir: str = "data",
              imp_dir: Optional[str] = None, const_dir: Optional[str] = None,
              logger: Optional[logging.Logger] = None) -> str:
    """Build and persist the constraint run of ``imp_run_id`` and return its id.

    The run builds from the case's Stage 3 section on the acc ``case.acc_id``.
    ``overrides`` replaces its knobs and is recorded in the sidecar.

    Parameters
    ----------
    case : CaseSpec
        The case that declares the Stage 3 section.
    imp_run_id : str
        The imp run to build from.
    label : str
        The label of the run in the registry.
    overrides : dict, optional
        ``{KNOB: value}`` that replaces knobs of the section (``--set``).
    data_dir : str, default "data"
        The directory that holds ``proc/`` and ``input/``.
    imp_dir : str, optional
        Where the imp run is read; None takes ``<data_dir>/proc/imp``.
    const_dir : str, optional
        Where the run is written; None takes ``<data_dir>/proc/const``.
    logger : logging.Logger, optional
        The logger of the run; None takes the module logger.

    Returns
    -------
    str
        The const run id.
    """
    case    = case.with_knobs("const", overrides or {})
    spec    = case.const
    _log    = logger or get_logger("stages")
    acc_id  = case.acc_id
    layout  = DataLayout(data_dir)
    acc_dir = layout.stage_dir("acc")
    if imp_dir is None:
        imp_dir = layout.stage_dir("imp")
    if const_dir is None:
        const_dir = layout.stage_dir("const")

    # ── 0  Initialise input registries (scan-and-bump) ────────────────────
    inputs    = InputRegistries.initialize(root=layout.input)
    acc_entry = inputs.acc.entry(acc_id)
    _log.info("0  Input acc: %s v%d (code=%s)",
              acc_entry["id"], acc_entry["version"], acc_entry["code"])

    # ── A. Load inputs ────────────────────────────────────────────────────
    # Stage 3 reads the built acc's bounds and masks too: every spec key but role.
    check_built_acc(acc_dir, acc_entry, inputs.acc, ALL_SPEC_KEYS)
    _log.info("Loading AccountingStructure '%s' from %s", acc_id, acc_dir)
    acc = acc_store.load(acc_id, storage_dir=acc_dir)
    _log.info("  nodes=%d  edges=%d  time=%s–%s",
              acc.n_nodes, acc.n_edges, acc.time_range[0], acc.time_range[-1])

    _log.info("Loading imputation run from %s", imp_dir)
    imp_registry = ImputationRunRegistry(storage_dir=imp_dir)
    agg_result = imp_registry.load(imp_run_id)
    _log.info("  f_agg shape=%s  coverage=%d edges  imp_run_id=%s",
              agg_result.f_agg.shape, agg_result.coverage.sum(), imp_run_id)

    # ── A2. Cross-stage consistency: imp must reference same acc.id+version
    imp_sidecar = imp_registry.load_sidecar(imp_run_id)
    imp_acc_ref = (imp_sidecar.get("parents", {})
                              .get("inputs", {})
                              .get("acc"))
    if imp_acc_ref and (imp_acc_ref.get("id"), imp_acc_ref.get("version")) \
                       != (acc_entry["id"], acc_entry["version"]):
        raise RuntimeError(
            f"acc mismatch: imp run was built on "
            f"acc {imp_acc_ref!r}, but this const run is using "
            f"{acc_entry['id']} v{acc_entry['version']}."
        )
    check_case(imp_sidecar, case)

    # ── A3. Cross-stage consistency: the Lp exponent of Stage 2 and Stage 3 ─
    imp_p = imp_sidecar.get("stage_config", {}).get("p")
    if imp_p is None:
        raise ValueError(f"imp run {imp_run_id} records no stage_config['p']; cannot "
                         f"check it against this const run's P_PROP={spec.P_PROP}.")
    if float(imp_p) != float(spec.P_PROP):
        raise ValueError(f"P_PROP mismatch: imp run {imp_run_id} was aggregated with "
                         f"p={imp_p}, but this const run has P_PROP={spec.P_PROP}.")

    ctx = CaseContext(case=case, acc=acc, inputs=inputs, data_dir=data_dir,
                      agg_result=agg_result, logger=_log)
    anchor_exempt, ctx.n_anchor_exempt = (spec.nodata_anchor_exempt(ctx)
                                          if spec.nodata_anchor_exempt is not None
                                          else (None, 0))

    # ── B. Assemble constraint engine ─────────────────────────────────────
    engine = ConstraintEngine(acc_struct=acc, storage_dir=const_dir,
                              knobs=spec.engine_knobs(),
                              nodata_anchor_exempt_mask=anchor_exempt)

    for builder in spec.builders(ctx):
        engine.register(builder)

    # ── C. Run and persist ────────────────────────────────────────────────
    _log.info("Running ConstraintEngine over %d timesteps", len(acc.time_range))
    parents = {
        "inputs": {
            "acc":    acc_entry,
            "params": ctx.param_refs,
        },
        "upstream": {"imp_run_id": imp_run_id},
    }
    stage_config = spec.stage_config(ctx)
    stage_config.update({
        "overrides": dict(overrides or {}),
        "case":      case.describe("const"),
    })
    constraint_run = engine.run(
        agg_result   = agg_result,
        timesteps    = [str(t) for t in acc.time_range],
        persist      = True,
        diag_plot    = spec.DIAG_PLOT,
        diag_year    = spec.diag_year,
        label        = label,
        parents      = parents,
        stage_config = stage_config,
    )

    # ── D. Summary ────────────────────────────────────────────────────────
    _log.info("ConstraintRun saved: %s  label=%s", constraint_run.run_id, label)
    _log.info("G shape: %s  (rows × edges)", constraint_run.G.shape)
    _log.info("Constraint type breakdown:\n%s",
              constraint_run.row_meta["type"].value_counts().to_string())
    _log.info("Sense breakdown:\n%s",
              constraint_run.row_meta["sense"].value_counts().to_string())
    return constraint_run.run_id


# Where --sankey writes its figures: a path, so not a knob (ADR 0045).
FIGS_DIR = os.path.join("figs", "psut")


@_locked("opt")
@stage_timer()
def run_opt(case: CaseSpec, const_run_id: str, label: str = "",
            overrides: Optional[dict] = None, *, prior_mode: str = "cold",
            data_dir: str = "data", const_dir: Optional[str] = None,
            logger: Optional[logging.Logger] = None) -> str:
    """Solve the constraint run ``const_run_id`` and return the opt run id.

    The knobs are those of :class:`~pysuto.knobs.OptKnobs` with the case's
    ``driver_knobs["opt"]`` and then ``overrides`` applied
    (:meth:`~pysuto.case.CaseSpec.knobs_for`). The sidecar records the knobs, the
    overrides and the case's values. The run is written to ``<data_dir>/proc/opt``; the
    accounting structure is read from ``<data_dir>/proc/acc`` and checked against the acc
    input registry under ``<data_dir>/input``.

    Parameters
    ----------
    case : CaseSpec
        The case that made the constraint run; it is recorded in the sidecar.
    const_run_id : str
        The constraint run to solve.
    label : str, default ""
        The label of the run in the registry.
    overrides : dict, optional
        ``{KNOB: value}`` that replaces knobs of ``OptKnobs`` (``--set``).
    prior_mode : str, default "cold"
        ``"cold"`` keeps each year's own prior, so the years are independent. ``"warm"``
        takes ``a_prior(t) = a*(t-1)`` and solves the years in series; it is the
        modelling prior, not Clarabel's factorisation reuse.
    data_dir : str, default "data"
        The directory that holds ``proc/`` and ``input/``.
    const_dir : str, optional
        Where the constraint run is read; None takes ``<data_dir>/proc/const``.
    logger : logging.Logger, optional
        The logger of the run; None takes the module logger.

    Returns
    -------
    str
        The opt run id.
    """
    _log = logger or get_logger("stages")
    knobs   = case.knobs_for("opt", overrides)
    layout  = DataLayout(data_dir)
    opt_dir = layout.stage_dir("opt")
    acc_dir = layout.stage_dir("acc")
    input_dir = layout.input
    if const_dir is None:
        const_dir = layout.stage_dir("const")

    _log.info("=== run_opt START ===")
    # The diagnostics below load the built acc: check its build record against the
    # const run's acc ref before the solve, so a refused run persists nothing (#53).
    const_sidecar = ConstraintRunRegistry(const_dir).load_sidecar(const_run_id)
    check_case(const_sidecar, case)
    const_parents = const_sidecar["parents"]
    check_built_acc(acc_dir, const_parents["inputs"].get("acc", {}),
                    InputRegistry("acc", root=input_dir), EDGE_UNIVERSE_ROLE_KEYS)
    _log.info("Loading Solver with ClarabelBackend (const_dir=%s)", const_dir)
    # Termination tolerances: see OptKnobs.
    backend = ClarabelBackend(tol_feas=knobs.TOL_FEAS,
                              tol_gap_rel=knobs.TOL_GAP_REL,
                              tol_gap_abs=knobs.TOL_GAP_ABS,
                              reduced_tol_feas=knobs.REDUCED_TOL_FEAS,
                              reduced_tol_gap_rel=knobs.REDUCED_TOL_GAP_REL,
                              reduced_tol_gap_abs=knobs.REDUCED_TOL_GAP_ABS,
                              max_iter=knobs.MAX_ITER,
                              direct_solve_method=knobs.DIRECT_SOLVE_METHOD)
    solver = Solver(backend, const_dir=const_dir, opt_dir=opt_dir, acc_dir=acc_dir,
                    input_dir=input_dir,
                    prior_mode=prior_mode,
                    n_workers=knobs.N_WORKERS,
                    qp_variables=knobs.QP_VARIABLES,)

    _log.info("Solving ConstraintRun '%s'", const_run_id)
    results = solver.solve_all(
        const_run_id,
        timesteps         = knobs.TIMESTEPS,
        feasibility_check = knobs.FEASIBILITY_CHECK,
    )

    optim_run_id = solver.persist(
        run_id       = const_run_id,
        results      = results,
        output_dir   = opt_dir,
        const_run_id = const_run_id,
        label        = label,
        stage_config = {
            "prior_mode": solver.prior_mode,
            **knobs.recorded(),
            "overrides":  dict(overrides or {}),
            "case_knobs": case.case_knobs("opt"),
            "case":       case.ref(),
        },
    )

    total_iter   = sum(r.iterations   for r in results.values())
    total_time   = sum(r.solve_time_s for r in results.values())
    max_residual = max(
        float(abs(r.residuals).max()) if r.residuals.size else 0.0
        for r in results.values()
    )
    _log.info(
        "Solved %d timesteps  total_iter=%d  total_time=%.2fs  max|residual|=%.3e",
        len(results), total_iter, total_time, max_residual,
    )
    _log.info("OptimRun saved as '%s' under %s", optim_run_id, opt_dir)

    const_run = solver.load_run(const_run_id)
    diag_dir  = os.path.join(opt_dir, optim_run_id, "diag")

    # One AccountingStructure for figures and ranking CSVs (loading it is the
    # expensive step); the diag's stats object owns the all-years frames both read from.
    acc  = acc_store.load(const_run.acc_id, storage_dir=acc_dir)
    diag = SolverDiag(OptRun.from_results(results, const_run, solver.conditioning),
                      label=label or optim_run_id, acc=acc)
    diag.summary()
    diag.plot(odir=diag_dir)

    _log.info("=== run_opt DONE ===")
    return optim_run_id


@_locked("uncprop")
@stage_timer()
def run_uncprop(case: CaseSpec, opt_run_id: str, label: str = "",
                overrides: Optional[dict] = None, *, data_dir: str = "data",
                logger: Optional[logging.Logger] = None) -> str:
    """Propagate the uncertainty of opt run ``opt_run_id`` and return the uncprop run id.

    The knobs are those of :class:`~pysuto.knobs.UncpropKnobs` with the case's
    ``driver_knobs["uncprop"]`` and then ``overrides`` applied; the sidecar records each.
    The opt run is read from ``<data_dir>/proc/opt`` and the run written to
    ``<data_dir>/proc/uncprop``.

    Parameters
    ----------
    case : CaseSpec
        The case that made the opt run; it is recorded in the sidecar.
    opt_run_id : str
        The opt run to propagate.
    label : str, default ""
        The label of the run in the registry.
    overrides : dict, optional
        ``{KNOB: value}`` that replaces knobs of ``UncpropKnobs`` (``--set``).
    data_dir : str, default "data"
        The directory that holds ``proc/``.
    logger : logging.Logger, optional
        The logger of the run; None takes the module logger.

    Returns
    -------
    str
        The uncprop run id.
    """
    _log = logger or get_logger("stages")
    knobs       = case.knobs_for("uncprop", overrides)
    layout      = DataLayout(data_dir)
    opt_dir     = layout.stage_dir("opt")
    const_dir   = layout.stage_dir("const")
    uncprop_dir = layout.stage_dir("uncprop")

    _log.info("=== run_uncprop START ===")
    _log.info("opt_run_id=%s  alpha=%.3f  exclude_scale_totals=%s",
              opt_run_id, knobs.ALPHA, knobs.EXCLUDE_SCALE_TOTALS)

    check_case(OptimRunRegistry(opt_dir).load_sidecar(opt_run_id), case)
    prop = KalmanUncProp(
        opt_dir              = opt_dir,
        const_dir            = const_dir,
        uncprop_dir          = uncprop_dir,
        bind_tol             = knobs.BIND_TOL,
        rank_tol             = knobs.RANK_TOL,
        exclude_scale_totals = knobs.EXCLUDE_SCALE_TOTALS,
    )

    result = prop.compute(opt_run_id, alpha=knobs.ALPHA)
    uncprop_run_id = prop.persist(result, opt_run_id, label=label, case=case.ref(),
                                 overrides=dict(overrides or {}))

    contractions = [
        1.0 - ts.diagnostics.trace_post / ts.diagnostics.trace_prior
        for ts in result.per_timestep.values()
        if ts.diagnostics.trace_prior > 0.0
    ]
    mean_contraction = sum(contractions) / len(contractions) if contractions else 0.0
    max_resid_hard = max(
        ts.diagnostics.max_resid_hard for ts in result.per_timestep.values()
    )

    _log.info(
        "UncPropRun '%s' persisted under %s  (n_t=%d, mean_trace_contraction=%.3f, "
        "max_resid_hard=%.3e)",
        uncprop_run_id, uncprop_dir, len(result.per_timestep),
        mean_contraction, max_resid_hard,
    )

    diag = UncPropDiag.from_uncprop_id(
        uncprop_run_id,
        uncprop_dir = uncprop_dir,
        opt_dir     = opt_dir,
        const_dir   = const_dir,
        imp_dir     = layout.stage_dir("imp"),
        acc_dir     = layout.stage_dir("acc"),
        label       = label,
    )
    diag.summary()
    paths = diag.plot()
    _log.info("Wrote %d diag files to %s", len(paths),
              os.path.join(uncprop_dir, uncprop_run_id, "diag"))
    _log.info("=== run_uncprop DONE ===")
    return uncprop_run_id


@_locked("psut")
@stage_timer()
def run_psut(case: CaseSpec, opt_run_id: str, label: str = "",
             timesteps: Optional[list] = None, *,
             data_dir: str = "data", sankey: Optional[list] = None,
             figs_dir: str = FIGS_DIR, png: bool = True,
             overrides: Optional[dict] = None,
             logger: Optional[logging.Logger] = None) -> str:
    """Materialise opt run ``opt_run_id`` as a tidy PSUT and return the psut run id.

    The opt run is read from ``<data_dir>/proc/opt`` and the PSUT persisted under
    ``<data_dir>/proc/psut``. The valuation the views default to is the ``PRIMARY`` knob
    of :class:`~pysuto.knobs.PsutKnobs`, set by the case's ``driver_knobs["psut"]`` and
    then ``overrides``; without it, the acc's content valuation.

    Parameters
    ----------
    case : CaseSpec
        The case that made the opt run; it is recorded in the sidecar.
    opt_run_id : str
        The opt run to materialise.
    label : str, default ""
        The label of the run in the registry.
    timesteps : list of str, optional
        The periods to materialise; None takes all.
    data_dir : str, default "data"
        The directory that holds ``proc/``.
    sankey : list of str, optional
        The periods whose World supply-use and process-network Sankeys are written to
        ``figs_dir``. ``[]`` selects the latest period; None writes none.
    figs_dir : str, default ``FIGS_DIR``
        Where the Sankeys are written (``figs/psut``).
    png : bool, default True
        Also write each Sankey as a PNG, when kaleido can render it.
    overrides : dict, optional
        ``{KNOB: value}`` that replaces knobs of ``PsutKnobs`` (``--set``).
    logger : logging.Logger, optional
        The logger of the run; None takes the module logger.

    Returns
    -------
    str
        The psut run id.
    """
    _log = logger or get_logger("stages")
    _log.info("=== run_psut START ===")
    knobs = case.knobs_for("psut", overrides)
    _log.info("opt_run_id=%s  primary=%s  timesteps=%s  data_dir=%s",
              opt_run_id, knobs.PRIMARY, timesteps or "all", data_dir)
    layout = DataLayout(data_dir)
    check_case(OptimRunRegistry(layout.stage_dir("opt")).load_sidecar(opt_run_id), case)
    psut = PSUT.from_opt_run(opt_run_id, timesteps=timesteps, data_dir=data_dir,
                           primary=knobs.PRIMARY)

    registry    = PsutRunRegistry(layout.stage_dir("psut"))
    psut_run_id = registry.register(
        psut,
        parents = {
            "inputs":   {"acc": psut.acc_ref},
            "upstream": {"opt_run_id": opt_run_id, "const_run_id": psut.const_run_id},
        },
        stage_config = {"primary":    psut.primary,
                        "overrides":  dict(overrides or {}),
                        "case_knobs": case.case_knobs("psut"),
                        "case":       case.ref()},
        label = label,
    )

    _log.info("PsutRun '%s' persisted under %s  %r", psut_run_id, registry.storage_dir,
              psut)

    if sankey is not None:
        export_world_sankeys(psut, sankey or [psut.latest()], figs_dir, png=png)
    _log.info("=== run_psut DONE ===")
    return psut_run_id

