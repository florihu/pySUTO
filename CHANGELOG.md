# Changelog

All notable changes to pySUTO are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

Milestone `architecture fixes` (#244–#272 and #228). The library and the copper application
sit behind deeper interfaces: one table of steps, one data layout, one knob record per
stage, one opt-run loader and one tidy view. Behaviour is unchanged: every copper check
chain from Stage 1 reproduces the 0.1.1 reference chain's 1,102 arrays bit for bit, and
Stage 5 now also stores each year's `lower_bound` and `keep` (#256). The check chains of
the milestone are in `docs/rep/` (the architecture-fixes check REP).

Milestone `architecture 2` (#273–#277) changes public names before the v1.0.0 freeze. Its
copper check chain from Stage 1 reproduces the reference chain's 1,162 arrays bit for bit
(the architecture-2 check REP in `docs/rep/`).

The audit raises (#348) and the two imputer σ rules (#238, #239) also land before the
freeze. They move no copper number: the pre-tag check chain from Stage 1 reproduces the
reference chain's 1,162 arrays bit for bit (the #355 REP in `docs/rep/`).

### Added
- Neutral solver telemetry. `QPResult` carries six new fields:
  - `primal_residual` and `dual_residual`
  - `rel_gap` and `abs_gap`
  - `reused` and `cold_restart`

  `OptimResult.telemetry` and the opt sidecar record them for each year. `SolverDiag` reads them, not Clarabel's key names. An old run loads unchanged, because the registry derives `telemetry` from `convergence`.
- The docstring check of the API reference also fails on a public name without a
  docstring (numpydoc GL08), now that every unit's exclusion file is empty (#326–#329).
- The public names of the input layer carry numpy docstrings for any case, and `docs/site/api_exclusions/input-layer.txt` is empty: the API pages of the unit come under the scope check (#326).
- The public names of Stages 2 and 3 (`relation`, `flow_node_balance`, `collector`, `agg`,
  `impute`, `constraints`, `lp`) carry numpy docstrings that state what each name does for any
  case. The unit's exclusion file `docs/site/api_exclusions/stages-2-3.txt` is empty, so the
  strict build checks these names and their API pages come under the scope check (#327).
- The public names of Stages 4 and 5 and of the drivers (`knobs`, `stages`, `compare`,
  `pipeline`, `layout`, `steps`, `commands`, `period`, `optrun`, `solver`, `qp`,
  `clarabel_backend`, `uncprop`, `posterior`) carry numpy docstrings that pass the API
  check, so the unit's exclusion file holds only its two constants (#328).
- Chapter 00 of the tutorial says why before what: the problem, why a σ-weighted quadratic
  program, the pipeline figure (`pipeline.svg`, drawn by `tools/draw_pipeline.py`, copied
  out by `python -m pysuto tutorial`), the toy's structure drawn from its accounting
  structure, A1 to A12 in plain words and the place of pySUTO among ODYM, STAN and the
  pedigree work. The tutorial gets one chapter header, one reference rule and one exercise
  form (`docs/agents/tutorial-style.md`), and the notebook test enforces them on the
  converted chapters (`CONVERTED`). An exercise cell is a skeleton, and a check given `...`
  prints "not attempted" and raises nothing (#205).
- Chapters 01 to 03 of the tutorial follow the conventions: a plain opening sentence, learning
  goals, a time estimate and a breadcrumb; assumptions cited as "assumption N". Each chapter
  runs its stage through the library call (`run_feed`, `run_imp`, `run_const`) and adds a
  multiple-choice prediction (exercises 1.2, 2.2 and 3.2, with `toy_score.check_1_2`,
  `check_2_2` and `check_3_2`). The chapters join `CONVERTED` (#206).
- Chapters 04 to 06 of the tutorial follow the conventions and build their stages from the
  library as a reader would: `Solver` with a `ClarabelBackend` at the toy's tolerances,
  `KalmanUncProp` at its `BIND_TOL` and `RANK_TOL`, and `PSUT.from_opt_run`, with no
  `ToyRun.stageN` call. A two-edge example comes before Eq. (2) and before Eq. (3). Chapter 04
  asks the reader to commit a guess of the source with the planted error
  (`toy_score.check_4_2` keeps it in `runs/guess.json`, `toy_score.read_guess` reads it).
  Chapter 05 lists the edges that the non-negativity rows hold at zero. Chapter 06 names
  Portua's mine a ghost flow and says where it comes from. Exercises 4.2, 5.2 and 6.2
  are not recomputations (#207).
- Chapters 07 and 08 of the tutorial follow the conventions. Chapter 07 scores the guess of
  exercise 4.2 (`toy_score.score_guess`; "no guess committed" without one) and measures how far
  the planted error spreads, with the chain whose Customs feed lacks it (`toy_ext.fix_input`):
  it moves `a*/truth` of the 2003 categories by under 0.25 pp, so most of their dip below the
  prior is not the error's (exercise 7.1 asks how far it spreads over the years). Chapter 08 gains a fourth experiment, which removes
  Portua's ghost flow through the system definition (`toy_ext.repair_ghost`), and a prediction
  before experiment 1 (exercise 8.1; the recomputation is now 8.2, in `toy_score`). The acc spec
  gains an optional `absent` list of `{sector, region}` pairs: a region that lacks a sector has
  no node and no edge of it, and `absent` is an edge-universe key when two versions are
  compared. A spec without it builds what it built before. `build_acc` now records the
  variant's own acc id (`toy_coproduct` where it recorded `toy`) (#208).
- CI builds the documentation site strictly on every push (the `docs` job), and
  `.readthedocs.yaml` builds it on Read the Docs with the same command. The built site has
  an `index.html` at its root that sends the reader to the home page, because Read the
  Docs fails a build without one (#323). `[project.urls]`,
  README.md and README_PYPI.md link the site (#322).
- The documentation site (`docs/site/`, built with Sphinx): the pages Home (the README's
  general sections), Method (`docs/architecture.md`), Workflow (`docs/workflow.md`) and
  Glossary (`GLOSSARY.md`), with their math and heading anchors. A relative link goes to a
  page, or to the file on GitHub at the build's commit. A scope check stops the build when a
  method page names a term of the copper application; three pages are excluded until they
  are case-neutral. The `docs` extra holds the build dependencies (#321).
- The API reference of the documentation site: pages for the declared public surface (the
  module reference's *Public API* column and the `__all__` of its modules), written from
  their docstrings, with links to the Python, numpy, scipy and pandas docs. numpydoc fails
  the strict build on a missing summary, `Parameters` entry or `Returns` section; the names
  that still lack them are listed per docstring unit in `docs/site/api_exclusions/`
  (`tools/api_surface.py`, #325).
- The public names of Stage 6, the diagnostics and the toy carry numpy docstrings: the
  tidy view, the blocks, the PSUT and PIOT, every diagnostic class and the Sankey
  functions, and the toy's runner, world and scoring. Their exclusion list
  (`docs/site/api_exclusions/stage-6-diag-toy.txt`) is empty, so the check covers them
  (#329).
- The eleven tutorial chapters are pages of the documentation site, in chapter order under the
  tutorial's README, with their stored outputs, a download link for each `.ipynb` and the
  chapter 06 Sankey as an interactive Plotly figure that loads the site's own `plotly.min.js`.
  The build never runs a notebook (`nb_execution_mode = "off"`) and does not edit one
  (`tools/docs_notebook.py`, #324). MathJax is served from the site's own files, and the build
  fails when a page loads a script or style sheet from another host (#324).
- Each tutorial chapter that can run in a browser has a "Run in the browser" button that opens
  it in JupyterLite, with the run order beside it. The site serves Pyodide 314.0.8, its
  packages, the wheel of the build's commit and the app from its own files, and the Pyodide
  kernel may not fall back to PyPI. The build checks the pinned downloads by sha256. It fails
  when a `jupyter-lite.json` or an HTML page of the app points to another host, and it drops
  the Google Fonts style sheet that `jupyterlite-sphinx` adds. A chapter that cannot run shows
  a note with its reason and has no button (`tools/docs_lite.py`, `docs/site/conf.py`, #332).
- `pysuto.steps`: one `Step` table drives `python -m pysuto run`, `compare` and the CLI.
  The subcommands `feed`, `imp`, `const`, `opt`, `uncprop` and `psut` take `--case`,
  `--data-dir` and `--set KNOB=VALUE`, and print their run id (#244).
- `python -m pysuto acc`, `solver-stats`, `solve-diag` and `uncprop-diag` replace the
  scripts of the same work (see Removed) (#244).
- `pysuto.layout.DataLayout`: the one place that joins the paths of a data dir (#244, #272).
- `pysuto.knobs.KnobSet` (`OptKnobs`, `UncpropKnobs`, `PsutKnobs`) carries the knobs of a
  stage with their defaults, types and recording. `CaseSpec.knobs_for` is the one place of
  the precedence: defaults, then the case, then `--set` (#260).
- `scripts/copper_stage1.py`: the Stage-1 build order is the table `STEPS` of `Step`
  rows with their guards. `run_stage1` runs it, `scripts/README.md` renders it, and a
  skipped or reordered step fails by name (#247).
- `scripts/feedprep/run_context.py`: `BuilderRun` is the one context of the four Stage-1
  builders (data dir, registry view, parents record, lock) (#248).
- `pysuto.optrun`: `load_opt_run` resolves the const parent and the recorded conditioning,
  and returns an `OptRun` with the year-local periods and the assembled solution (#269).
- `pysuto.period.PeriodQP` selects a year's rows once, conditions sigma once and serves the
  QP, the feasibility probe, the objective score and the read-back (#254).
- `pysuto.posterior.PosteriorSystem`: the per-year active-set reduction, whitened QR,
  kappa, aggregates and draws of Stage 5 (#255).
- `Conditioning.prior_of` in `pysuto._conditioning`: the one rule that pairs a run's cold
  prior with its `sigma_a`, read by the Solver, the QP, Stage 5 and both stats diags (#253,
  #270).
- `pysuto.tidyview.TidyView` and `Provenance`: PSUT and PIOT share one provenance record
  by reference, and the renderer reads declared attributes (#257).
- `pysuto.blocks`: one block taxonomy (`classify_blocks`, `pivot`) for the PSUT blocks and
  the PIOT's Z, D and y (#271).
- `pysuto.relation.edge_catalog.EdgeCatalog` describes an edge by name and serves series
  grouped over time (#250). `pysuto.impute.network_sigma.NetworkSigma` holds the
  sigma rules of `NetworkImputer` (#266). `pysuto.admissibility` is one vectorised
  node-pair table (#245).
- `pysuto.impute.screens.ScreenContext` and the `FeedRegistry` protocol of
  `pysuto.collector` state the Stage-2 inputs (#267).
- `pysuto.constraints.engine.EngineKnobs`: a frozen record, built by `ConstSection`, that
  carries the Stage-3 knobs to the engine (#268).
- `ToyRun` (module `pysuto.tutorial.toy`) carries the toy run's tree, label and case. The
  toy splits into `toy.py` (case and runner), `toy_world.py` and `toy_score.py` (#259).
- `BaseOutputRegistry.adopt` registers a sidecar-only run, for a test that needs a parent
  without its result. The registries' entry and JSON helpers are public: `RegistryEntry`,
  `json_dump`, `json_load`, `NpEncoder` (#262).

### Changed
- Six checks raise `ValueError` where they skipped, fell back or only warned, so a wrong
  result cannot pass. `KalmanUncProp.compute` raises when a year's `kappa_max` exceeds
  `KAPPA_RAISE_ABOVE` (renamed from `KAPPA_WARN_ABOVE`, since it no longer warns).
  `PIOT.L` raises when the spectral radius of `A` is 1 or more, and its message now
  names `ρ(A)`, not a singular `I − A`. `acc_store.load` raises when
  `bounds_l.npy` or `bounds_u.npy` is missing, instead of loading the default bounds.
  The copper application's `rebuild_values` raises on a born leg whose region the raw rows
  never carry, and `load_root_trade` raises `ValueError`, not `SystemExit`, on an unmapped
  BACI code. No copper number moves. The timestamp format of the sidecars is unchanged.
  `ConstraintRun.created_at` and `provenance.md` now come from `now_iso()`. The `uncprop`
  diag logs its per-figure lines in `plot()`, where it printed them (#348).
- The bounds-clip is one rule for every imputer. A value that the ledger writes outside
  the edge's bounds is clipped and its σ widens to the clip gap, `Lp(σ, |val − clipped|)`,
  as the network imputer's clip already did. Before, the write kept σ. `PriorLedger` and
  `ImputationEngine` take the exponent `p` (default `P_DEFAULT`; the case's `P_PROP` in a
  run). A case that clips no edge in the engine is unchanged (ADR 0004 am.).
- The flat prior's level-3 scale is the median of the edge's own valuation, not of Mass
  and CC together. A valuation with no finite non-zero value keeps the unit scale. A case
  in `noisy_zero` mode is unchanged (ADR 0013 am.).
- The Stage-3 diagnostics share one prior residual `G·a0 − c` and one loader.
  `ConstDiagnostic`, `ConstStatsDiagnostic` and `SolverStatsDiagnostic` compute `G·a0` in one place.
  The figure labels read `|G·a₀ − c|`, the glossary's residual; no figure value moves.
  `ConstDiagnostic.from_saved` loads the run through `ConstraintRunRegistry`.
  The run must be listed in its parent directory's `registry.json`.
  No public name changes.
- **Breaking:** `PSUT.to_piot` and `PIOT.from_psut` lose the `level` argument.
  `PIOT` loses `PIOT.level` and its `level` constructor argument.
  `pysuto.piot.LEVELS` and `PIOT._require` are removed.
  `A`, `L`, `footprint`, `embodied_trade`, `ew_mfa` and `sda` work on every PIOT.
  `to_piot(level=...)` raises `TypeError`.
  `pysuto.piot.market_share_network` is now private (`_market_share_network`).
  `_allocate` and `_carry` are folded into it.
  No PIOT number moves.
  `market_shares`, `CONSTRUCTS` and `construct` stay (#277).
- Chapters 09 and 10 of the tutorial follow the chapter style. The Ministry feed of
  chapter 09 reads a table that `toy_ext.write_ministry` writes, through `run_feed`, and the
  chapter points to `toy_coproduct`, the knob sweeps and `scripts/feedprep/`. The case file
  of chapter 10 imports nothing from `pysuto.tutorial`: its `stage1` hook uses the public
  `acc_store`, `AccountingStructure.from_spec` and `run_feed`. The reader types the command
  as a `!python -m pysuto run` cell, turns `SIGMA_A_CV_MIN` with `--set` on `const`, and
  predicts which edge gives way when a second, poorer source disagrees with the gauge
  (exercise 10.1). Exercise 9.1 asks which seam takes a row that links two years. The toy
  chain is unchanged; the seams chain is identical on every array of `imp`, `const` and
  `opt` (#209).
- `docs/architecture.md` and `docs/workflow.md` describe the library for any case. The
  passages about copper, its sources and its numbers moved to the application README
  (`scripts/README.md`), the examples use the toy, and the scope check now covers both
  pages (#330).
- The glossary splits by kind of code. `GLOSSARY.md` holds the terms of the library and names
  no copper term, so it is a page of the documentation site. The 26 terms that only the
  copper application uses are in `scripts/GLOSSARY.md`, in the same format. The Glossary
  page leaves the exclusion list of the scope check (#331).
- The toy's Stage 3 registers copper's non-negativity rows (`FlowBoundsBuilder`, ADR 0039):
  a toy posterior is negative only on the signed stock change, Stage 4 iterates and Stage 5
  reads an active set. `TruthDiag.covered()` counts an edge held at its bound
  (`σ_a* = 0`) as covered when `a*` is within `BOUND_TOL` (1e-6) of the truth. The tutorial
  chapters, the toy module and the notebooks' outputs follow. `toy_ext.break_tolerance`
  loses its `bands` and `label` arguments: the base chain already iterates. `ToyRun.stage4`
  takes the worker count that the driver resolves from the case's knobs, so both take the
  same solve path: a serial run reuses the factorisation and stops at another point inside
  the gap tolerance (#204).
- Input format: every selector cell has one wildcard set, `*`, `nan`, `none` and the empty
  string, case-folded, plus a `None` or NaN cell. Before, a params table knew `None` but not
  `none` or `NONE`, and a mask or acc-spec cell knew `nan` but not `none`. `same` stays a
  params-only extension. The params, sum-constraint and acc-store readers keep a cell `NA`
  (Namibia) as a label; in a params value column, `NA`, `N/A` or `null` now raises
  as any other non-number does, where it read as a blank before (#340).
- `Solver` defaults to `prior_mode="cold"` and `qp_variables="defects"`, the drivers' defaults;
  it defaulted to `"warm"` and `"flows"`. `n_workers` stays 1. A caller that relied on the
  old defaults passes them (ADR 0009 amended; measurement #344) (#235).
- `PSUT.from_opt_run(opt_run_id, timesteps=None, *, data_dir="data", primary=None)` takes
  a data dir. It no longer takes `opt_dir`, `const_dir`, `acc_dir` and `input_dir` (#272).
- Stage 5 stores each year's `lower_bound` and `keep`, and two records pin its per-year
  diagnostics and its `stage_config`. The uncprop diag reads these facts and does not
  recompute them (#256).
- `UncPropRunRegistry.load` refuses an uncprop run stored before the per-year diagnostics,
  with a `ValueError` that says to re-run Stage 5 (#256).
- `ConstraintEngine` takes its Stage-3 knobs as one `knobs=EngineKnobs`, with no default
  of its own. A case section that omits a Stage-3 knob raises `ValueError` when the section
  is built (#268).
- `SolverDiag` and `SolverStatsDiagnostic` take an `OptRun` (#269).
- `classify_blocks` and `BLOCKS` move from `pysuto.psut` to `pysuto.blocks` (#271).
- Every stage function, and the toy's stages, take the stage lock for their call,
  re-entrant for the holding thread and joined by the processes they start. A held lock
  stops `python -m pysuto run` with `StepFailed` naming the holder (the step's child
  refuses), not with `LockHeld` from the parent (#261).
- The loaders of a const run and an opt run read only the year-local block format. An
  older run raises one `ValueError` that names pysuto 0.1.1, the last version that reads
  it (#228).
- Each case section records every knob by derivation. Copper and the toy keep only their
  extras in `stage_config` (#258).
- A node with a missing label raises in the admissibility table (#245).
- `PriorLedger.write` is the one place that clips an imputed value to its bounds (#249).
- The Stage-1 and Stage-2 internals are restructured with no change to the arrays: the
  ICSG parse is one in-memory call, `parse_yearbooks`, over the yearbooks with one label
  module (`icsg_labels.py`, #265); `copper_feed` splits into `copper_labels`,
  `copper_inputs` and the feed specs, and `feedprep` takes one `TradeLabels` record (#264);
  `run_feed` owns the fan options and the hook provenance (#246); `acc.node_ids_of` is the
  one frame-to-node-ids lookup (#263); the constraint engine delegates to `activation`,
  `bounds`, `partition` and `validate` (#251, #252); `pysuto._provenance` holds the
  short-code, timestamp and sha256 helpers (#262).
- One Sankey export in `pysuto.diag.psut` (`export_world_sankeys`, `write_sankey`) serves
  `run_psut` and the toy, and it reads the unit from the accounting structure (#272).
- `pysuto.impute.StockLeg` is now `StockChangeLeg`, and `TruthDiag.residual_rank` is now
  `defect_rank` (figure `truth_residual_rank.png` is now `truth_defect_rank.png`), the
  names of GLOSSARY.md "Stock-change leg" and "Defect". No alias stays (#347).

### Removed
- **Breaking:** `pysuto.uncprop.BaseUncProp` is removed. Nothing typed against it.
  `KalmanUncProp` is a plain class with `METHOD = "kalman"`. Its `compute` and `persist`
  keep every parameter. The persisted format is unchanged.
- **Breaking:** the class `pysuto.feed.DataFeed` and the module `pysuto/feed.py` are removed.
  `ConcordanceTable` has no base class. `WeightMatrix(UncertaintyMixin)` sets its own attributes.
  `DataFeedMetadata` loses `cv_total`, `F_root_sum`, `sigma_root_mean` and
  `computation_timestamp`. `DataFeedMetadata.fill_computed` is removed too.
  The sidecar of a new feed run holds the first three values in `stage_summary.propagation`.
  Its `feed_metadata` holds the input fields only. `propagation_summary(sidecar)` in
  `registry.feed` reads both layouts, so runs on disk keep loading.
  `feed.pkl` and `result.npz` do not change (#273).
- Three helpers of `toy_ext`: `params_from_template`, `register_feeds` and `run_case`.
  Chapter 10 now does their work with pandas, its own `stage1` hook and a `!` cell.
  The check `check_10_1` moves to `toy_score` (#209).
- The `--primary` flag of `python -m pysuto psut` and the `primary` parameter of
  `stages.run_psut`: `--set PRIMARY=VALUATION` is the one way to set the valuation the
  views default to, and `timesteps` moves up to the fourth positional parameter of
  `run_psut` (#342).
- The scripts `acc.py`, `collect_aggregate_impute.py`, `constraints.py`, `run_solver.py`,
  `uncertainty_propagation.py`, `psut.py`, `solver_stats.py`, `solve_diag.py` and
  `uncprop_diag.py`. Their subcommands: `acc`, `imp`, `const`, `opt`, `uncprop`, `psut`,
  `solver-stats`, `solve-diag` and `uncprop-diag` of `python -m pysuto` (#244).
- `pysuto._step`: the pipeline runs each step as a child process of its own subcommand
  (#244).
- The read paths for runs without the year-local block format: in the const and opt
  loaders, Stage 5, Stage 6 and the diags (#228, #269).
- `scripts/parse/icsg_parse/icsg_paths.py`, replaced by `icsg_labels.py` and
  `yearbook_common.py` (#265).

### Fixed
- A relative link that the documentation site sends to one of its own pages shows its text.
  On the site built from 03d7469, 101 such links showed none, for example "The chapter list
  is in ." on Home. The strict build now fails on a link without text (`empty_links` in
  `tools/docs_site.py`). `-b linkcheck` is clean. It skips the links to the repository at
  the build's commit, because the build checks them against the tracked files. It skips the
  anchors of GitHub's Markdown pages, and `tests/copper/test_readme_links.py` now checks
  them (#333).
- The method pages name no script of the application: the solver probe and the report
  script of Stage 5 left `docs/architecture.md`, and the sweep driver's options moved from
  `docs/workflow.md` to the Sweeps section of `scripts/README.md` (#333).
- The input registry reads the label of a feed from `meta.xlsx` first. It no longer tries
  `conc.xlsx`, which has no `Meta_name` column, so a registered feed logs no warning (#209).
- A runtime without threads (Pyodide, the browser) solves each year of Stage 4 in a fresh
  Clarabel call, as the threaded solve does, and takes `n_workers` as 1. Where threads exist,
  the serial solve still reuses the KKT factorisation, so no run there changes. Before, the
  browser's `a*` moved by up to 3e-2 kt from the stored outputs (`pysuto._platform`, #332).
- A stage writes its sidecar where `resource` has no `getrusage` (Pyodide). The peak memory is
  then `null` (#332).
- In the browser the registries write parquet files from bytes in memory, because
  `to_parquet(path)` left a file of 0 bytes there (`write_parquet`). `emit` counts its rows
  with `intp`, which `np.repeat` needs where `intp` has 32 bits (wasm32). On other platforms
  the files and arrays stay the same (#332).
- On Windows, the taker of a stale stage lock, and a holder releasing its lock, retry the
  removal for about a second while another process reads the lock file. Before, they
  failed with `PermissionError` (WinError 32) instead of taking or releasing it (#279).
- pySUTO runs on pandas 3, and the `pandas<3` cap is lifted (#199).
  - The acc node index built from a spec keeps a missing `entity_sub` as `None`.
  - The ICSG 2014 parser splits a missing cell as the text `nan`, as before, where the
    pandas 3 string dtype kept it missing.
  - The edge index keeps `object` labels, and `clean_prices` casts `Unit` to `object` before
    it fills the unit labels.
  - The output on pandas 2.3.3 is unchanged.
- `tools/refresh_tutorial.py` runs the notebook kernels on one BLAS thread with MKL's
  compatible kernels. Stage 5's σ_a* of a fully determined edge is `sqrt(1 − κ)` with
  `1 − κ` at rounding level, so the thread count moved the toy's printed σ and interval
  lines by about 1e-6 relative between refreshes (#288).

## [0.1.1] - 2026-11-30

The repo cleanup release (#298). The library holds the method, `scripts/` the copper
application and `tools/` the repo tooling, and a CI job runs the library with the
application deleted. Windows is a supported platform. Two fixes of milestone `manuscript
final` move copper's numbers: common-set sum-row Σz² +0.050 % vs `opt_20261119_130302_b20f0dba`,
the 0.1.0 reference chain (the REPs of #313 and #314). `opt_20261124_141714_e2892160` is the
new reference chain. The toy chain is identical to 0.1.0's, 248 arrays. The check chains
of this release are in `docs/rep/` (the 0.1.1 check REP).

### Added
- Windows support: a `windows` CI job runs the suite and the toy chain, and `publish` waits
  for it. The README states what Windows support means, and the classifiers name Linux and
  Windows (#291, #296).
- A CI job `library` deletes `scripts/` and `tests/copper/` and runs `tests/`: the library
  passes without the copper application (#304).
- `CONTRIBUTING.md` tells an outside contributor how to report, set up, change, test and
  submit a change (#339).
- README tests: a name the code lacks, a module the README omits or a CLI flag the README
  omits turns the suite red.
- A CI status badge beside the PyPI badge in the README.

### Changed
- No imputer writes a primary that a relaxed close recorded as assumed absent. Before,
  `time_interp` could fill one (ADR 0010, #312). In copper, one prior edge (CER→CP, Slovakia,
  2000) goes from 5.80 to 0 kt CC (#314).
- Copper's BACI parse reads its pedigree CV from `meta.xlsx`, and it averages `cv_scale`
  over every code of a root leg. The BACI feed σ moves on 842 edges (ADR 0033, #233, #240,
  #313).
- The repository layout:
  - `tools/` holds the repo tooling: the issue audit, the input status, the tutorial
    refresh, the milestone rates and the run pruning (#303).
  - `tests/copper/` holds every test that imports or runs `scripts/` or reads copper's
    input tables (#304, #337).
  - The README serves a newcomer in about 210 lines. The architecture is in
    `docs/architecture.md`, the run workflow in `docs/workflow.md`, and the map of the
    copper application in `scripts/README.md` (#305).
  - Each `GLOSSARY.md` entry is a term, its definition and its aliases (1,506 → 1,172 lines,
    the 200 terms unchanged). The detail is in `docs/architecture.md` (#306).
  - Comments and docstrings state the invariant or the reason, without issue, round or
    run-id history (#299, #307, #308).
  - `scripts/explo/` is a frozen record: each script names the commit it last ran
    against. `TODO.md` is now `docs/history/TODO.md` (#301).
  - Every ADR status line opens with its status word, and `docs/rep/README.md` indexes the
    REPs (#300).
- `results_figs.py` writes a vector PDF beside each PNG (#319).

### Fixed
- `python -m pysuto`, the step children, the Stage 1 builders and the log files write UTF-8
  on every platform. The console log replaces a character its stream cannot encode, and
  keeps the record (#293, #335).
- On Windows, the stage lock asks the OS whether a holder runs, instead of
  `os.kill(pid, 0)`, which is a Ctrl+C there (#294). A driver that races for a stale lock
  is refused with `LockHeld`, and does not crash with `PermissionError` (#338).
- `.gitattributes` keeps every text file LF, so a `core.autocrlf=true` clone hashes the
  tracked inputs and `case_sha256` like a Linux clone (#292).
- A sweep's scratch store exists on every platform (`/dev/shm`, else the temp dir). A
  scratch run that survives its deletion raises (#295).
- A sidecar's wall time reads `time.perf_counter`; on Windows it ticked at about 15.6 ms
  (#336).
- `python -m pysuto compare` keys a stored file with POSIX separators, and a missing case
  file is named as copyable text (#334).

### Removed
- Two modules leave the library (#302, ADR 0047): `pysuto.feedprep` (re-export netting, trade
  shares, ore-grade carry) is now `scripts/feedprep/`, copper's application code, imported as
  `feedprep`; `pysuto.utils` (`get_path`) is now `scripts/parse/icsg_parse/icsg_paths.py`,
  beside the only parsers that call it.
- The 14 input tables with no licence leave git: the feed concordances, metadata and
  weights under `data/input/feed/`, and the `params` tables `icsg_aggregates`,
  `ore_grade`, `scrap_share`, `stock_bounds` and `stripping_ratio`. Only the CC BY 4.0
  tables of `LICENSE-DATA` stay tracked. Older commits, `v0.1.0` among them, still hold
  the 14 tables (#297).
- From the tracked tree: the paper skeleton, the supervisor deliverables, the March figures
  and the conference abstracts in `docs/conf/` (#300), and two uncited exploration scripts
  (#301).

## [0.1.0] - 2026-11-24

The reviewed release. The final review (#155) audited the code at `v0.1.0rc1` on 17 review
dimensions in 9 review units, then fixed what it found under one rule: every fix leaves the
copper reference chain and the toy chain bit-identical. The check chains and their array
counts are in `docs/rep/` (the final review's check REP) and in each fix ticket's closing
comment. No published number moves.

### Added
- Every run sidecar records what produced it: the package version, git commit and dirty
  flag, the Python and numerical-stack versions, the stage's wall time and peak memory; a
  feed run also records its Lp exponent, hooks and knobs (#210).
- `python -m pysuto compare` aligns the imp's per-feed rows by feed id, so a feed order
  alone is no difference (#211).
- `pysuto.acc_store`: the persisted form of an accounting structure in its own module,
  with a JSON header; it still reads a structure saved by 0.1.0rc1 (#243).
- `lp.P_DEFAULT`, the one definition of the Lp exponent, and `lp.lp_combine_axis`, the
  one vectorised Lp combination (#224).
- The three feed drivers answer `--help` without building anything (#219).
- Tests that guard the structure: the import direction against README §5's layer table
  (#217), the public surface a second case imports (#218), both build-order guards through
  their entry points (#221), Stage 5's three SI invariants on the block path and Eq. S7's
  σ_a branch (#222), and the unit audits' missing tests (#278–#286).

### Changed
- Loading copper's accounting structure takes under a second and 0.4 GB instead of 27 s
  and 10 GB, and building it 15 s instead of 3 min: the unused 70-million-row edge table
  is no longer built, written or read (#243).
- A case owns every σ argument of its imputers and constraint builders; the library keeps
  no σ defaults of its own (#224).
- Build-time checks raise instead of logging, at the inputs copper never has: Stage 2
  (#282), Stage 3 (#283), Stage 4's conditioning and solver statuses (#284), Stage 5
  (#285), Stage 6 (#286), the accounting structure's bounds and spec (#278).
- The copper labels left in the library moved to the copper case, and the label gate
  covers sector and region names (#220).
- The report scripts read their point counts, base runs and intervals from named runs
  (#221).
- `run_solver.main` defaults to the cold prior, like the CLI; the feasibility message
  points to the input behind a conflicting row instead of advising to drop it (#219).
- The stage lock's stale takeover is atomic, and a builder run by the Stage 1 hook joins
  the pipeline's hold (#279).
- The solver diagnostics divide by the conditioned σ the QP used (#284).
- Every ADR has one Status line and each decision's code its ADR tag (#223); the README,
  GLOSSARY.md, CLAUDE.md and the agent docs say what the code does (#225).
- The tutorial's provenance tree names its feed runs, and chapters 00–07 print no library
  log lines (#203).

### Removed
- Stage 5's full-G posterior path, `KalmanUncProp(block_size=)` and the `uncprop`
  (scikit-sparse) extra; `Solver.solve_timestep` (#214).
- `AccountingStructure`'s callable-rules constructor mode and six tests-only members
  (#215); `AccountingStructure.save`/`load` (now `acc_store.save`/`load`), `A`, `A_nodes`
  and `edge_index_all` (#243).
- `feedpipe.run_feed_pipeline`, `ConcordanceTable.save`/`load`, `WeightMatrix.apply`
  (#280); `scripts/migrate_registries.py` (#279); the uncited exploration and parse scripts
  (#213, #281); write-only fields and an ignored parameter (#216).

### Data
- The licence check of the ICSG/S&P-derived tables (`scrap_share`, `stock_bounds`,
  `ore_grade`) is recorded on #182 before the tag; a table that fails leaves `current/`
  and is listed here.

## [0.1.0rc1] - 2026-11-19

The packaged release candidate: `pyproject.toml`, the MIT licence and the CC BY 4.0 data
licence, CI, and the PyPI release (#118, #195).
