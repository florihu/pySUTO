# Workflow

How a run is made and recorded: the driver walk-through, the run ids, the sidecars, the input registries, the knobs and the sweep. The stages themselves are in [architecture.md](architecture.md); the README holds the quickstarts.

> Contributors / LLM assistants: see [CLAUDE.md](../CLAUDE.md) for behavioural rules.

> **Tuning knobs are UPPER_CASE names**: the Stage 2 and 3 knobs (`P_PROP`, `Q_REG`, `ALPHA_MIN_REG`, `FLAT_DEFAULT_CV`, time-imputer settings, Stage 3 σ floors) are fields of the case spec (the case module, #120), the others fields of the knob sets `OptKnobs`, `UncpropKnobs` and `PsutKnobs` in the `# USER CONFIGURATION` block of [knobs.py](../src/pysuto/knobs.py) (solver tolerances). [`config/config.yaml`](../config/config.yaml) holds only `pipeline.acc_id`; `load_config()` parses nothing else. Modules keep their existing kwarg signatures, so library use (tests, REPL) still works with module defaults.

```python
from pysuto.acc import AccountingStructure
from pysuto.collector import FeedCollector
from pysuto.config import load_config
from pysuto.feedpipe import run_feed
from pysuto.registry import DataFeedRegistry
from pysuto.input_registry import InputRegistries
from pysuto.impute import (
    ImputationEngine, FillImputer, NetworkImputer,
    TimeImputer, FlatPriorImputer,
)
from pysuto.relation.sources import Fill, ParamSource, trade_scope
from pysuto.constraints import (
    ConstraintEngine, MassBalanceBuilder, RatioConstraintBuilder,
)
from pysuto.clarabel_backend import ClarabelBackend
from pysuto.solver import Solver
from pysuto.uncprop import KalmanUncProp
from pysuto.diag import AggDiagnostic, ImpDiagnostic

cfg           = load_config()           # config/config.yaml: pipeline.acc_id only
ACC_ID        = cfg.pipeline.acc_id     # "toy"
P_PROP        = 1.3                     # global Lp exponent — a driver constant
Q_REG         = 3.0                     # parametric fill's backward-branch knee sharpness
ALPHA_MIN_REG = 0.05                    # parametric fill's inverse-multiplier floor

# ── Stage 0: initialise the input registries (scan-and-bump) ─────────────
# Walks data/input/{feed,acc,params,mask}/<id>/current/ and bumps any id whose
# load-bearing files have changed since the last registered version.
inputs = InputRegistries.initialize(root="data/input")

# ── Stage 1: one feed build per data source ───────────────────────────────
# A FeedSpec names a feed's loaders, concordance policy and hooks (the toy's three
# synthetic feeds are registered by pysuto.tutorial.toy_world.run_stage1); run_feed
# reads the registered inputs (values.csv, conc.xlsx, meta.xlsx) of data_dir,
# builds, propagates and registers the feed run.
registry = DataFeedRegistry(odir="data/proc/feed/registry")
registry.load_index()

for spec in feed_specs:
    entry = run_feed(spec, acc_id=ACC_ID, data_dir="data")   # entry.run_id, .run_dir

# ── Stage 2: aggregation + imputation ─────────────────────────────────────
collector = FeedCollector(registry=registry, acc_struct=acc)
collector.select(["survey", "bureau"])             # input feed-ids → latest run wins
agg_result = collector.aggregate(p=P_PROP)

agg_diag = AggDiagnostic(agg_result, acc_struct=acc, label="toy")
agg_diag.summary()

# Every params.csv resolves through the input registry, so the run's sidecar
# records the exact (param_id, version) that fed each fill.
def csv(param_id):
    return str(inputs.params.resolve(param_id) / "params.csv")

engine = ImputationEngine(acc_struct=acc)
# Cascade, iterated to a fixpoint: trade seeds → network closure → parametric
# fallback on whatever the network leaves undetermined (the toy's CASCADE_ORDER).
engine.register_cascade(
    [
        FillImputer(Fill(ParamSource.from_params(csv("conc"), acc, twin=True),
                         "forward", trade_scope(acc), id="trade"), "trade", p=P_PROP),
        NetworkImputer(eff_csv=csv("eff"), conc_csv=csv("conc"),
                       stripping_ratio_csv=csv("stripping_ratio"),
                       stripping_sigma=1.0e6, p=P_PROP, q=Q_REG,
                       alpha_min=ALPHA_MIN_REG, cv_cap=NETWORK_CV_CAP,
                       stock_sectors=("Stock",), id="network"),
        FillImputer(Fill(ParamSource.from_params(csv("conc"), acc), "both", id="conc"),
                    "parametric", p=P_PROP, q=Q_REG, alpha_min=ALPHA_MIN_REG),
    ],
    max_iter=10,
)
# Terminal imputers, in order.
engine.register(TimeImputer(window=3, method="linear", min_obs=2, gap_inflation=1.05,
                            interpolate_only=True, p=P_PROP))
engine.register(FlatPriorImputer(acc_struct=acc, mode="noisy_zero", sigma_high=1.0e6,
                                 p=P_PROP))
param_refs = [inputs.params.entry(pid) for pid in ("conc", "eff", "stripping_ratio")]

agg_result = engine.run(agg_result)
agg_diag.plot(odir="data/proc/imp/toy/diag", show=False)
ImpDiagnostic(agg_result, acc_struct=acc, label="toy").plot(odir="data/proc/imp/toy/diag")

from pysuto.registry import ImputationRunRegistry
imp_registry = ImputationRunRegistry(storage_dir="data/proc/imp")
imp_run_id = imp_registry.register(
    agg_result,
    label    = "toy baseline",
    parents  = {
        "inputs": {"acc": inputs.acc.entry(ACC_ID), "params": param_refs},
        "upstream": {"feed_run_ids": [s["feed_run_id"] for s in collector.selected]},
    },
    imputers = engine.imputers,
)

# ── Stage 3: build the constraint system ──────────────────────────────────
const_engine = ConstraintEngine(acc_struct=acc, knobs=CASE.const.engine_knobs())
const_engine.register(MassBalanceBuilder(mask="massbal_scope"))

# The toy's three ratio params: soft conc and eff rows, a hard stripping ratio.
RATIO = dict(sigma_rel_floor=RATIO_SIGMA_REL_FLOOR, scale_abs_floor=RATIO_SCALE_ABS_FLOOR)
for param_id, hard in (("conc", False), ("eff", False), ("stripping_ratio", True)):
    const_engine.register(RatioConstraintBuilder.from_csv(
        str(inputs.params.resolve(param_id) / "params.csv"),
        acc_struct=acc, hard=hard, **RATIO))

constraint_run = const_engine.run(
    agg_result = agg_result,
    timesteps  = [str(t) for t in range(2001, 2006)],
    label      = "toy",
    parents    = {
        "inputs": {
            "acc":    inputs.acc.entry(ACC_ID),
            "params": [inputs.params.entry("conc"), inputs.params.entry("eff"),
                       inputs.params.entry("stripping_ratio")],
        },
        "upstream": {"imp_run_id": imp_run_id},
    },
)
# Persists to data/proc/const/<const_run_id>/ where const_run_id is
# const_<YYYYMMDD_HHMMSS>_<8-char-uuid>.

# ── Stage 4: solve per timestep ───────────────────────────────────────────
# A bare Solver is cold and solves the defects form, as the drivers do; pass
# prior_mode="warm" or qp_variables="flows" to opt out, n_workers=N to solve N periods at once.
solver = Solver(ClarabelBackend(), const_dir="data/proc/const")
results = solver.solve_all(
    run_id=constraint_run.run_id,
    timesteps=[str(t) for t in range(2001, 2006)],
    feasibility_check="all",
)
optim_run_id = solver.persist(
    run_id=constraint_run.run_id,
    results=results,
    output_dir="data/proc/opt",
    label="toy",
)
# results[t].F_opt   → optimised flow vector (block path: year-local over cols_t)
# results[t].eps_opt → slack on free-cone rows
# results[t].residuals = G_t @ F_opt - c_t   (≈0 on hard rows, ≈ε on free rows)
# results[t].cols_t / rows_t → global indices of the year-local slices 

# ── Stage 5: posterior uncertainty propagation ───────────────────────────
prop = KalmanUncProp(
    opt_dir     = "data/proc/opt",
    const_dir   = "data/proc/const",
    uncprop_dir = "data/proc/uncprop",
)
uncprop_result = prop.compute(optim_run_id, alpha=0.05)
uncprop_run_id = prop.persist(uncprop_result, optim_run_id, label="toy")
# uncprop_result.per_timestep[t].sigma_a_star  → (E,) posterior std
# uncprop_result.per_timestep[t].lower / upper → (E,) Gaussian CI, clipped to [l, u]

# ── Stage 6: PSUT / PIOT (reads the opt run, not Stage 5) ─────────────────
from pysuto.psut import PSUT
from pysuto.registry import PsutRunRegistry

psut = PSUT.from_opt_run(optim_run_id, data_dir="data")  # acc via opt → const sidecars
psut_run_id = PsutRunRegistry("data/proc/psut").register(
    psut,
    parents = {
        "inputs":   {"acc": {"id": psut.acc_id}},
        "upstream": {"opt_run_id": optim_run_id, "const_run_id": psut.const_run_id},
    },
    label   = "toy",
)
piot = psut.aggregate(region="World", keep_crossings=True).to_piot("market_share", level="L")
# psut.table        → one row per edge × period × valuation, in blocks S/U/Y/E/O/P/W
# piot.footprint("E", "2005"), piot.ew_mfa("2005") → derived views, never persisted
```

## Output run-id format

All six stages mint run-ids using one harmonized pattern:

```
{stage}_{YYYYMMDD_HHMMSS}_{8-char-uuid4-hex}
```

`stage ∈ {feed, imp, const, opt, uncprop, psut, sweep}`; a feed run embeds its feed id
(`feed_<feed_id>_…`, e.g. `feed_survey_20260915_105105_187857d6`).  No label, acc-id,
or parent run-id is embedded — the label lives only in the registry, and parent
references live in the per-run sidecar `metadata.json`.

## Per-run sidecar `metadata.json`

Every run writes a self-contained sidecar at `<run_dir>/metadata.json`:

```jsonc
{
  "run_id":     "imp_20260518_143055_b7e2f3a1",
  "stage":      "imp",
  "label":      "toy baseline",
  "created_at": "2026-05-18T14:30:55Z",
  "parents": {
    "inputs": {                                     // input-registry refs
      "acc":    {"id": "toy", "version": 2, "date": "...", "code": "...", "label": "..."},
      "params": [{"id": "conc", "version": 2, ...}, ...]
    },
    "upstream": {                                   // upstream output runs
      "feed_run_ids": ["feed_20260518_141055_aaaa1111", ...]
    }
  },
  "stage_config":  { ... },
  "stage_summary": { ... },
  "environment": {                                  // what produced the run (#210)
    "pysuto_version": "0.1.0rc1", "git_commit": "84572e4...", "git_dirty": false,
    "python": "3.9.19", "numpy": "...", "scipy": "...", "pandas": "...",
    "pyarrow": "...", "clarabel": "..."
  },
  "footprint": {"wall_s": 41.7, "peak_rss_mb": 912.4}
}
```

`environment` and `footprint` are written by `build_sidecar` for every stage and sit
outside `parents`, so `python -m pysuto compare` (which reads only `parents.inputs` of a
sidecar) is blind to them. `git_commit` and `git_dirty` (tracked files only) come from
the repository of the package directory and are `null` without git metadata; a package
that is not installed is `null`. `wall_s` is the stage body's wall time
(`registry.stage_timer`, set around `run_feed` and `stages.run_imp` ... `run_psut`;
`null` outside a timer). `peak_rss_mb` is the *process* peak resident memory so far
(`getrusage`; `null` on Windows), so a driver that runs several stages in one process
reports the maximum of them all; `python -m pysuto run` starts a fresh child per step.
A feed run's `stage_config` records the Lp exponent `p` it propagated with, the spec's
policy fields, the qualified name of each hook and `knobs` (the module constants the
hooks read).

The top-level `registry.json` per stage is a trimmed index:
`{run_id, stage, label, created_at}` per entry.  Everything richer is in
the sidecar.

## Input registry (`data/input/`)

Four kinds (`feed`, `acc`, `params`, `mask`), each with its own per-kind
`registry.json`:

```
data/input/<kind>/
├── registry.json
└── <id>/
    ├── current/      ← live working copy; user edits here
    ├── v1/           ← snapshot; unchanged files = hardlinks to the prior snapshot
    └── v2/
```

When `InputRegistries.initialize()` runs at the top of any init script,
the registry hashes the *load-bearing* files in each `<id>/current/`
and compares against the latest registered version.  If anything
changed, `v_{N+1}/` is materialised — with **hardlinks** for files
unchanged from the prior version, fresh copies for files that changed.
Registering is a pipeline step's call. A lookup or a diagnostic uses
`InputRegistries.load()`, which resolves against what is registered and
never versions a `current/` (#93).

Load-bearing files per kind:

| Kind | Load-bearing files |
|---|---|
| `params/<id>/` | `params.csv`, plus `parents.json` where a builder writes one (`trade_shares`, #53) |
| `acc/<id>/` | `root.ods`, `bounds.ods`, `rules.ods`, `masks.csv` (optional; an absent file hashes to empty), plus `acc.json` where an id declares its acc spec in one file (#57, [ADR 0046](adr/0046-an-accounting-structure-is-declared-by-a-spec.md)); `python -m pysuto acc` builds from `acc.json` when the version holds it, refuses a version that also holds the ODS/CSV files, and writes `build_record.json` beside the structure it builds (#53) |
| `mask/<id>/` | `rules.csv` |
| `feed/<id>/` | per-feed declared list; default = "every file in `current/` not matching `*.bib` / `*.md`" |

Downstream runs record `(id, version)` in their sidecar
`parents.inputs.*` so any output run-id can be traced back to the exact
input-bytes that produced it.

## Pipeline and knobs

A **knob** is an UPPER_CASE field of a stage's `KnobSet` ([knobs.py](../src/pysuto/knobs.py)): the case spec's
section for Stages 2 and 3 ([case.py](../src/pysuto/case.py), #120), `OptKnobs`, `UncpropKnobs` and `PsutKnobs` for
Stages 4–6 (their defaults are the `# USER CONFIGURATION` block of `knobs.py`). `CaseSpec.knobs_for(stage, overrides)` is
the one place a stage's knobs are resolved: the defaults, then the case's `driver_knobs`, then the overrides, each
checked against the type of the default. Every stage is a subcommand of the package command, built from the one
table of [steps.py](../src/pysuto/steps.py) (`STEP_TABLE`, #244). The Stage 2–6 subcommands take `--set KNOB=VALUE`
(repeatable; VALUE a Python literal, type-checked against the default before the stage
loads anything) and `--run-id-file PATH`; the applied pairs land in the sidecar's
`stage_config["overrides"]` of Stages 2–6, beside the effective values (Stage 5 records its four
knobs under their lower-case names, Stage 6 its `primary`). The `stage_config`
of Stages 2–4 records every knob of the `KnobSet` (`KnobSet.recorded`, under the lower-case name of
the knob) plus, for Stages 2 and 3, the values of the section's optional `extra_config` hook. For example:

```bash
python -m pysuto opt --case toy --data-dir data --const-run-id <id> \
    --set TOL_GAP_REL=1e-6 --set QP_VARIABLES=flows
```

Every stage subcommand takes `--case` (required), `--data-dir` (required), `--label` (default the case id) and `--run-id-file`, and prints the run id it persisted (`feed`: the feed run ids, one per line). The stage function it calls holds the stage lock of `<data-dir>/proc` (#261), so a notebook that calls `pysuto.stages.run_*` is refused the same way (with `LockHeld`; a step of `pysuto run` fails in its child, and the run stops with `StepFailed` naming the holder). What differs between stages follows from the table:

| Option | `feed` | `imp` (2) | `const` (3) | `opt` (4) | `uncprop` (5) | `psut` (6) |
|---|---|---|---|---|---|---|
| upstream run | none | `--feed-run-id` (repeatable) | `--imp-run-id` | `--const-run-id` | `--opt-run-id` | `--opt-run-id` |
| `--set` (knobs) | no | yes | yes | yes | yes (`ALPHA`, `BIND_TOL`, `RANK_TOL`, `EXCLUDE_SCALE_TOTALS`) | yes (`PRIMARY`) |
| `--config` | no | yes | yes | no: Stage 4 reads the acc id from the const sidecar | no | no |
| run directories | none | `--imp-dir` (output) | `--imp-dir` (input), `--const-dir` (output) | `--const-dir` (input) | none | none |
| own flags | none | `--pin-inputs-from` | none | `--prior-mode cold\|warm` | none | `--timesteps`, `--sankey`, `--figs-dir`, `--no-png` |

A stage takes a run directory (`--imp-dir`, `--const-dir`, #108) where a sweep redirects it to a scratch store: the `relocatable` stages of the table. The builds and the re-renders that are not stages are commands too: `python -m pysuto acc --id <id> --data-dir <dir>`, `solver-stats <opt_run_id> --years …`, `solve-diag <opt_run_id>` and `uncprop-diag <uncprop_run_id>`, each with `--data-dir`. `solver-stats` takes its `opt_run_id` as a required argument.

[pipeline.py](../src/pysuto/pipeline.py) composes the stages as steps (#103). It runs each
step in a fresh child process, the subcommand of its name (`python -m pysuto imp …`, the command line `Step.argv` writes from the table), that calls the `pysuto.stages.run_*`
function with the same overrides (the child's `--set`; the child's memory
returns to the system, ADR 0045), never importing `scripts/`, and threads the run ids into a `Chain` ([ADR 0045](adr/0045-knobs-are-overridden-at-the-driver-boundary.md)):

```python
from pysuto.pipeline import Chain, Pipeline

base  = Chain.from_opt_run("<opt_run_id>")     # resolves const, imp, feeds
chain = Pipeline(steps=("imp", "const", "opt"), base=base, case="toy").run(
    {"imp.P_PROP": 1.5, "const.P_PROP": 1.5}, label="p = 1.5")  # <stage>.<KNOB> keys
```

`steps` is any contiguous slice of `ALL_STEPS` (`feed, imp, const, opt, uncprop, psut`; a sweep varies the knobs of `STEPS`, `imp, const, opt`); the first step reads its
upstream from `base`. Knobs listed in `pipeline.TIED` (the cross-stage `P_PROP`) must be
set together and to one value. A driver exiting non-zero raises `StepFailed` with the tail
of its output (`<data-dir>/logs/pipeline/<slug>_<step>.log`, the label with every run of characters outside `[\w.-]` replaced by `_`). Every registry-writing driver takes
`data/proc/.stage.lock` (#101), so a pipeline and a hand-run subcommand cannot interleave.

A **sweep** runs a set of chains that differ only in knob values and records them as one
`sweep` run (#105), after scikit-learn's `ParameterSampler` / `ParameterGrid`. An `Axis`
is one knob, or a tied set sharing one value, with a list of values or a scipy
distribution (`Axis.interval(keys, lo, hi, log=False)`). A **random** sweep (the default)
draws `n_points` from a seeded, scrambled Latin hypercube, so every list level gets the
same share of points; a **grid** sweep runs every combination of list values:

```python
from pysuto.pipeline import Axis, Sweep

sweep = Sweep(Pipeline(base=base, case="toy"), [
    Axis.interval(("imp.P_PROP", "const.P_PROP"), 1.1, 1.5),           # tied
    Axis.interval("const.SIGMA_C_ABS_FLOOR", 1e-6, 1e-3, log=True),
    Axis("imp.CASCADE_ORDER", [("trade", "network", "conc"),
                               ("network", "trade", "conc")]),
], n_points=30, seed=20261021)
sweep.plan()       # distinct runs per step: a sweep over solver knobs runs imp and const once
sweep_id = sweep.run(label="knob sweep")
```

Points are drawn at declaration and run one after another; within a sweep a step whose
upstream runs and overrides an earlier point already ran reuses that run. A point whose
driver fails is recorded `failed` with its output tail and the sweep goes on. Unless set,
sweep points pass `opt.FEASIBILITY_CHECK = "none"` (#104). Before the first point the
sweep refuses to start when the planned runs (`STEP_GB` per step run) plus a 3 GB reserve
exceed the free disk; it records the git commit and refuses to `resume` at another one.
`scripts/sweep.py` declares a sweep in its USER CONFIGURATION block (`--dry-run`,
`--resume <sweep_id>`).

With `keep_intermediate=False` (`KEEP_INTERMEDIATE` in `scripts/sweep.py`, #108) only the
last step's runs reach `data/proc`. The pipeline writes `imp_dir` / `const_dir` into each step's spec, so each
point's imp and const runs (≈ 0.93 GB) land in `<scratch_dir>/<sweep_id>/`, a RAM-backed
tmpfs (`/dev/shm/pysuto-sweep`), and deletes a run as soon as no remaining point reuses
it. A point then costs the opt run's 0.08 GB of disk, and the manifest still names its imp
and const runs, so the point can be rebuilt from its overrides. Those opt runs cannot be
loaded by `SolverDiag` afterwards (their const is gone); the solve renders its diag while
the const still exists. A reboot empties the store, and `resume` reruns the dropped steps of
the points not done.

```
data/proc/sweep/sweep_<YYYYMMDD_HHMMSS>_<8hex>/
    metadata.json     parents.upstream = the base chain; stage_config = steps, mode,
                      n_points, seed, axes, fixed, commit, dirty, scipy
    manifest.json     per point: overrides, status, run ids, reused steps, times, error
    diag/             the sweep score script: points.csv, outcomes.csv, categories.csv,
                      retention_by_year.csv, sensitivity.csv, year_profiles.csv,
                      sensitivity_by_year.csv, verdicts.csv, SW-R-01, 02, 04–07
                      figures (SW-R-03 retired, #117)
```

The application can score a finished sweep against its base chain. The score script reads only the const run of the base and the opt runs of the points. The [Sweeps section of the application README](../scripts/README.md#sweeps) describes its outcomes, its criteria, its figures and the measured runs.

**Comparing two chains (#157).** `python -m pysuto compare --data-dir <dir> --base <leaf> [<leaf> ...] --new <leaf> [<leaf> ...]` is the acceptance test of a refactor or a fix. It walks each chain from its leaf run ids up `parents.upstream`. It pairs the stages that both chains have (feeds by feed name). It compares every stored array of every `.npy`, `.npz` and `.parquet` file, the imputation log included, and the `parents.inputs` of each run. The comparison checks dtype, shape, NaN positions and values, with no tolerance. Stage 2 stores its per-feed rows (`agg_result.npz`: `F`, `Sigma`, `Omega`) in `--feed-run-id` order. The command aligns the same feeds in another order by `feed_ids` and notes "feed order differs"; this is no difference (#211).

A check chain from Stage 1 is judged on its arrays. Its feeds' `parents.inputs` differ from the reference's by design: a Stage 1 that runs builders registers new versions of their outputs (a params file byte-identical and hardlinked, its `parents.json` naming the new feed run, #53's guard), and the rebuilt feeds record the current acc version (#161). The [numbers section of the application README](../scripts/README.md#copper-numbers-behind-the-method-pages) names the measured versions.

The command prints one line per paired run. It names every differing array as `<file>::<key>` with its first differing index. It lists the stages that only one chain has as skipped (no difference). It writes nothing under `<dir>` (no log, no lock). It exits 0 when the chains are identical, 1 on a difference and 2 on a usage error. A leaf names itself and its ancestors. A psut run and an uncprop run both hang off the opt run, so a full chain takes both leaves (`--base psut_<a> uncprop_<b>`). The command does not compare `feed.pkl`, `diag/` and the `stage_config` of the sidecar. A reference chain against itself (`--base` and `--new` both its two leaves, `--data-dir data`) is identical; the application README holds the measured run.
