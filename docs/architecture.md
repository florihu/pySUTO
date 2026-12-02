# Architecture and module reference

How pySUTO is built: the six stages, their mathematics, the modules and the import direction. The README is the entry point; [workflow.md](workflow.md) holds the run ids, the sidecars, the registries and the knobs; the vocabulary is in [GLOSSARY.md](../GLOSSARY.md).

> Contributors / LLM assistants: see [CLAUDE.md](../CLAUDE.md) for behavioural rules.

## Table of contents

1. [Overview](#overview)
2. [Architecture](#architecture)
   - [Stage 1 — Datafeed](#stage-1--datafeed)
   - [Stage 2 — Aggregation & Imputation](#stage-2--aggregation--imputation)
   - [Stage 3 — Constraint building](#stage-3--constraint-building)
   - [Stage 4 — Solver](#stage-4--solver)
   - [Stage 5 — Posterior uncertainty propagation](#stage-5--posterior-uncertainty-propagation)
   - [Stage 6 — PSUT/PIOT builder](#stage-6--psutpiot-builder)
   - [Glossary detail — framework and cross-stage](#glossary-detail--framework-and-cross-stage)
3. [Module reference](#module-reference)
4. [Import direction](#import-direction)
5. [References](#references)

---

## Overview

The problems pySUTO addresses, the six stages and the twelve commitments that no case can change (*What the framework assumes*) are in the [README](../README.md#how-it-works).

---

## Architecture

The data-flow diagram of the six stages, with the sweep beside Stages 2–4, is in the [README](../README.md#how-it-works).

Stage 6 branches off Stage 4 beside Stage 5 rather than after it: v1 materialises the point estimate `a*` and does not read the posterior σ ([ADR 0007](adr/0007-downstream-psut-piot-follows-piolab-suh-no-external-io-lib.md)). The sweep is no stage: it re-runs a slice of Stages 2–4 once per knob point, takes its feed runs from the base chain, and is scored from the points' opt runs ([Pipeline and knobs](workflow.md#pipeline-and-knobs)).

**Orthogonal architecture** — cross-cutting concerns (top) crossing every stage, over the layered one-way import stack (bottom):

```
ORTHOGONAL CROSS-CUTTING CONCERNS   (one service across the stages;
                                     a split cell: Stages 1–3 differ from 4–6)

               Stage 1    Stage 2    Stage 3    Stage 4    Stage 5    Stage 6
               Datafeed   Agg+Imp    Constr.     Solver   Posterior  PSUT/PIOT
             ┌──────────┬──────────┬──────────┬──────────┬──────────┬──────────┐
Registry     │   feed   │   imp    │  const   │   opt    │ uncprop  │   psut   │
(run store)  │ registry │ registry │ registry │ registry │ registry │ registry │
             ├──────────┴──────────┴──────────┴──────────┴──────────┴──────────┤
Provenance   │ sidecar metadata.json · parents.inputs (versioned) ¹            │
(lineage)    │ + parents.upstream  (run_id chain, re-discovered)               │
             ├─────────────────────────────────────────────────────────────────┤
Logging      │ get_logger(name) per module; a driver calls start_run_log() —   │
             │ one file per module + one per run; loggers funnel to root ²     │
             ├────────────────────────────────┬────────────────────────────────┤
Config /     │ load_config(config.yaml) ·     │ no registry read: the inputs   │
inputs       │ InputRegistries.initialize()   │ come with the upstream run id; │
             │ acc/feed/params/mask, hash-    │ the built acc's build record   │
             │ bumped — read every run        │ is checked vs. the acc ref ³   │
             └────────────────────────────────┴────────────────────────────────┘
¹ Stages 1–3 fill parents.inputs; Stage 4 records the const run's acc ref there only
  when warm (the warm prior reads the acc), Stage 5 parents.upstream alone, and
  Stage 6 the const run's acc ref (id and version).
² A driver calls start_run_log(data_dir, name) (#190); importing pysuto writes nothing.
  A Stage 2–6 sidecar's stage_config.case names its case: case_sha256 is the
  identity (sha256 of the case module), case_source is informative (`path:<abspath>`
  by design, so it may be an ephemeral path) (#187).
³ `python -m pysuto acc` writes build_record.json ({id, version, code} of the acc input version
  it built from) beside the built acc. Stages 2, 3, 4 and 6 check it
  against their acc ref before they load the acc (#53), and Stage 2 checks each feed
  run's acc ref against its own. Two versions are compared by their specs, read from
  the registry's vN/ (#119), on the keys the consumer reads: a feed run on the
  edge-universe keys (sectors, regions, valuations, times, supply, use, tradable,
  accounting); Stages 4 (warm) and 6 against the built acc on those plus the roles;
  Stages 2 and 3 against the built acc on every key (bounds, masks, roles). A version
  that declares no roles (acc/copper v4 and older) is compared through the copper
  binding; any other differing key is logged at info level, and the ODS-or-JSON format
  does not count. A structure without the record warns (raises under --pin-inputs-from).

modules:  Registry=registry/ (BaseOutputRegistry · _sidecar · make_run_id)
          a sweep, no stage, keeps its runs in its own sweep registry
          Logging=logging.py   Config=config.py + input_registry.py

LAYERED MODULE STACK   (imports flow downward only — never upward)

┌────────────────────────────────────────────────────────────────┐
│  tutorial (top, beside the stage drivers) — tutorial/          │
│  toy: a case declared in code, acc spec, synthetic feeds,      │
│  params, the six stages wired into a run tree; imported by     │
│  nothing in pysuto                                             │
│  pipeline.py  ·  Pipeline · Sweep — calls pysuto.stages for    │
│  Stages 2–6, each step in a child process that resolves the    │
│  case reference; never imports scripts/ or the tutorial        │
│  scripts/                                                      │
└──────┬─────────────────────────────────────────────────────────┘
       │
       ▼  imports
┌────────────────────────────────────────────────────────────────┐
│  domain  ·  acc → conc → unc (mixin) · masks · relation        │
│          ·  flow_node_balance (St2–St3 prior check)            │
└──────┬─────────────────────────────────────────────────────────┘
       │
       ▼  imported by
┌────────────────────────────────────────────────────────────────┐
│  pipeline (the 6 stages)                                       │
│  feed → feedpipe → collector → agg → impute/ → constraints/    │
│       → solver → uncprop                                       │
│  psut → piot   (St6 — reads persisted runs; imports acc,       │
│                 logging, registry; never solver or uncprop)    │
└──────┬─────────────────────────────────────────────────────────┘
       │
       ▼  consumed by (never imports back up)
┌────────────────────────────────────────────────────────────────┐
│  diagnostics (leaf)  ·  diag/  — emits PNGs and the Plotly     │
│  Sankeys; never imported into the data layer · diag/truth.py   │
│  scores a synthetic case's estimates against its ground truth  │
└────────────────────────────────────────────────────────────────┘

cross-cutting (import nothing from the data layer):
  any layer    : logging · config · lp (lp_combine)
  all stages   : registry/  (BaseOutputRegistry + _sidecar provenance)
  St4–St5 only : _conditioning (Conditioning · condition_prior · condition_sigma_c)
  St3 only     : _sigma_lift (SigmaLift: the Lp lift of σ_a and σ_c)
  plugin seam  : BaseImputer→ImputationEngine (St2) ;
                 BaseConstraintBuilder→ConstraintEngine (St3) ;
                 OptimResultsLike protocol: solver result → PSUT (St4→St6) ;
                 CONSTRUCTS × LEVELS in PSUT.to_piot (St6; suh_product = #20)
```

| Stage | Module(s) | Input | Output |
|---|---|---|---|
| 1 — Datafeed | `feedpipe.py`, `feed.py`, `conc.py`, `unc.py`, `meta.py`, `registry/` | raw flow data + Excel sidecar | `DataFeedRegistry` entries: `W`, `F_root`, `σ_root` |
| 2 — Aggregation & Imputation | `collector.py`, `agg.py`, `impute/` | selected feed IDs | `AggregationResult`: `f_agg`, `σ_agg`, `Ω`, `ImputationLog` |
| 3 — Constraint building | `constraints/` | `AggregationResult` | `ConstraintRun`: `G`, `c(t)`, `σ_c(t)`, bounds |
| 4 — Solver | `solver.py` | `ConstraintRun` | `OptimResult` per timestep |
| 5 — Posterior uncertainty | `uncprop.py` | `OptimRun` + upstream `ConstraintRun` | `UncPropResult`: `σ_a*(t)`, `lower(t)`, `upper(t)` |
| 6 — PSUT/PIOT builder | `psut.py`, `piot.py`, `blocks.py`, `diag/psut.py` | `OptimRun` (+ `ConstraintRun` → `acc` through provenance) | `PsutRun`: tidy PSUT, one parquet per period; `PIOT` views and Sankeys derived on demand, never persisted |
| Sweep (no stage) | `pipeline.py`, `diag/sweep.py` | base chain + axes | `sweep` run: per point its overrides, status and run ids; scored by `scripts/sweep_diag.py` |

**One command runs the chain (#125).** `python -m pysuto run --case <id> [--from <stage>] [--to <stage>] [--data-dir D] [--base <opt_run_id>] [--label L] [--config C]` runs the six stages one after another, each in a fresh child process (#186; each is the subcommand of its name, `python -m pysuto <step> …`), `--from`/`--to` any of `feed, imp, const, opt, uncprop, psut` (default the whole chain): each child resolves the `--case` reference, calls its `pysuto.stages.run_*` function with `--data-dir`, and `--config` reaches Stages 2–3 only (the only stages that read one); each stage is also a subcommand of its own with an explicit upstream run, `--set KNOB=VALUE` and its own flags (`imp --feed-run-id …`, `const --imp-run-id …`, `opt --const-run-id … --prior-mode`, `uncprop --opt-run-id …`, `psut --opt-run-id … --sankey`), all generated from the one table of `pysuto.steps` (#244), and the command needs no `scripts/` directory. Each step's stdout goes to `<data-dir>/logs/pipeline/<slug>_<step>.log` (the slugified label) under the stage lock. `--from feed` is the case's Stage 1 hook (`CaseSpec.stage1`): the toy writes its synthetic feeds; copper's (`scripts/copper_stage1.py` `run_stage1`) runs the automatic rows of the table `STEPS` (rendered in `scripts/README.md`, *Stage 1*) in its load-bearing order and returns the three feed run ids; the manual rows stay by hand. A file-path case may import the modules beside it, as a script run by Python does: `resolve_case` puts the file's folder first on `sys.path` (if absent) before it executes the file. Any later `--from` takes its upstream from `--base <opt_run_id>`, the base chain's parents as `Chain.from_opt_run` resolves them. `--data-dir` is required and the command runs from any directory, its file logs under `<data-dir>/logs` (copper's Stage 1 hook still runs its two feed-prep scripts from `scripts/`); the toy's six stages take about 25 s under their own labels (`python -m pysuto run --case toy --data-dir /tmp/toy`).

---

### Stage 1 — Datafeed

**What this stage does.** Runs once per data source. Reads metadata (including pedigree quality scores) from an Excel sidecar, builds a concordance table mapping source edges to root edges, assembles a sparse weight matrix, applies it to the source flow vector, and propagates pedigree-derived uncertainty through the concordance map. Results land in the `DataFeedRegistry`.

**Inputs:** raw flow data, classification mapping tables, Excel metadata file.
**Outputs per feed:** weight matrix `W`, root flow vector `F_root`, standard deviation `σ_root`, metadata sidecar.

**Two preprocessing scripts run before the feed pipelines and write into the input registry, so their order matters:** `scripts/build_baci_reexport.py` reads the registered gross BACI version and writes a **netted** one — re-exported tonnage re-attributed from the hub to its true origin and destination, with a residual ledger beside it ([ADR 0027](adr/0027-re-exports-are-re-attributed-at-feed-time.md)) — and must run before `scripts/baci_feed.py`; `scripts/build_trade_shares.py` then builds the ICSG fan weights from that netted matrix ([ADR 0002](adr/0002-single-endpoint-rows-fan-out-not-replicate.md) option D, [ADR 0024](adr/0024-fan-domestic-leg-bounded-by-own-production.md)) and must run before `scripts/icsg_feed.py`.

**Stock changes fan by supply, not by residual.** For the signed stock-change legs (MESC, USC) the trade-share builder draws a reported change from the region's cathode supply in proportion: its own production on the domestic leg, and each partner's cathode exports to it, read from the Cathode→FU leg, on the import legs. A region with neither leaves the change to the net-stock seed. BACI's own cathode fan books all of its trade on FU, so stock-change legs carry no BACI prior ([ADR 0043](adr/0043-a-stock-change-is-drawn-from-its-regions-cathode-supply.md)).

**A non-producer's zero is reported, not missing.** Where a region ICSG covers produces none of a product that year, by its raw ICSG production, the ICSG feed says so with an **observed zero**: covered at 0 and never filled by an imputer. It sits on the region's domestic concentrate leg where the trade shares weigh it at 0, priced by the feed's own knobs `OBSERVED_ZERO_CV` and `OBSERVED_ZERO_FLOOR_KT` (`scripts/copper_feed.py`) as `σ = max(OBSERVED_ZERO_CV·|U|, OBSERVED_ZERO_FLOOR_KT)` on the usage `U` its fans distribute (the same form as the net-stock seed, but a separate pair of constants that Stage 1 sets and no sweep varies), and on the edge its own mine (MF→Concentrate) or SX-EW (SXEW→CSXEW) output would leave on, priced at `OBSERVED_ZERO_FLOOR_KT`, ICSG's reporting resolution, unless another input (crude ore, an ore grade) reports that output there. The hard balances carry the zero up the mine chain. The solver then has to settle the region's smelter intake and exports against its imports in the open. The cathode legs (#96) were measured and rejected ([ADR 0024](adr/0024-fan-domestic-leg-bounded-by-own-production.md) amendments, #76, #96, #97, #200).

> **⚠ Any change to the ICSG *or* BACI feed invalidates the trade-share weights — rebuild them.**
> `build_trade_shares.py` reads both: the netted BACI matrix *and* the ICSG feed's own production
> (`icsg_intake_production`), which is what the [ADR 0024](adr/0024-fan-domestic-leg-bounded-by-own-production.md)
> domestic bound is computed against. Fan ICSG with stale weights and that bound is applied to the
> *previous* release's production, silently. Nothing detected it — `icsg_feed.py` loaded whatever
> version was registered and printed it, with no check that it post-dated the `values.csv` it was
> fanning. This happened for four consecutive rounds and cost 6.2 percentage points of sum-row z²;
> rebuilding alone moved 21,709 kt CC from domestic residual onto import legs. Since #53 the builder
> writes `parents.json` beside `params.csv` — the BACI feed run and the `baci`, `icsg`, `conc` and
> `eff` versions it read — and `icsg_feed.py` refuses weights whose parents differ from what is in
> force. The full order after a feed change is the table `STEPS` in `scripts/copper_stage1.py`,
> rendered in `scripts/README.md` (*Stage 1*) with each step's reads, writes and guard; the hook
> `run_stage1` runs its automatic rows and checks its manual ones first, so a skipped or reordered
> step fails by name.
>
> Since #63 the ICSG parse reads BACI too: `icsg_clean.py --baci-version N` nets imported anode
> off the direct-to-refinery route using the registered **gross** BACI parse vN and records N in
> the ICSG input's `parents.json`. `build_baci_reexport.py --source-version N` refuses to net when
> that record names another version or none, so a BACI parse change re-runs the ICSG parse before
> the netting.
>
> Check which weights a run used: `data/proc/feed/registry/<run_id>/metadata.json` →
> `parents.inputs.trade_shares.version`. `build_trade_shares.py` also refuses to build when the
> newest BACI feed run was built from an older `baci` input than the one in force (rerun
> `baci_feed.py` first).
>
> **One edge of the order is a loop, and the hook does not run it.** `build_ore_grade.py` reads the
> newest ICSG and crude-ore feed runs' `F_root` (ore mass, mine output) and the ICSG feed reads its
> `ore_grade` params for the observed zeros, so the grades are built from the *previous* ICSG run.
> The builder records those runs and the `eff` / `conc` versions in `parents.json` beside
> `params.csv` (the form of the trade-share record), which makes a stale grade readable in the sidecar; no
> guard refuses it, because after any hook run the newest ICSG run is by construction newer than the
> grades. Rebuild it by hand (`python scripts/build_ore_grade.py`) after the feeds when the ICSG or
> crude-ore feed changed, then rerun `icsg_feed.py`.
>
> **Registering the gross BACI version** (the step between the parse and `icsg_clean.py`) is by
> hand: `baci_parse_feed.py` writes `data/input/feed/baci/v0/`; set aside any
> `current/reexport_*.csv` (a leftover `reexport_ledger.csv` makes a gross version look netted, and
> `icsg_clean.py` refuses it), copy `v0/{values,quantity_recon,quantity_cv_scale}.csv` into
> `current/`, and register (`InputRegistries.initialize`; every build script does it on start).
>
> **Hand runs take the stage lock.** `build_baci_reexport.py`, `build_trade_shares.py`,
> `build_ore_grade.py` and `icsg_clean.py` write registries, which have no locking of their own,
> so each takes `<data-dir>/proc/.stage.lock` like a stage function; under the Stage 1 hook, whose
> `run_feed` holds it, the two it runs join that hold (`run_feed` names its process the holder in the children's `PYSUTO_STAGE_LOCK_PID`).

#### The parse layer (`scripts/parse/`)

Upstream of the feed pipelines, one reader per source turns a published release into the tidy
`values.csv` a feed consumes. It is worth naming explicitly: a source-format quirk that survives the
parse is indistinguishable from real data by the time it reaches the solver, and three of the last
four correctness rounds were defects here rather than in the model.

| | chain | writes |
|---|---|---|
| **ICSG** | `icsg_clean.py --baci-version N --to-feed` runs the whole chain in memory: `icsg_yearbooks.parse_yearbooks` reads the yearbooks with `icsg_{2005,2014,2023f}.py` (one per yearbook layout; `2023f` reads the 2023 and 2025 yearbooks, so four vintages are combined), `icsg_comb.py` combines the vintages, `process_icsg.py` turns stock levels into NAS per vintage and merges, and `icsg_labels.py` holds every region label; then `icsg_clean.py` reads the registered gross BACI parse vN for imported anode (#63). The yearbooks' sha256 go into `icsg_flows_clean_parents.json` | `data/input/feed/icsg/current/values.csv` + `parents.json` |
| **BACI** | `baci_parse/baci_parse_feed.py` | `data/input/feed/baci/v0/values.csv` + `quantity_recon.csv`, `quantity_cv_scale.csv` |
| **Crude ore** | `crude_ore_parse_feed.py` (the Kroiss workbook; the only source of the crude-ore feed) | `data/input/feed/crude_ore/v0/values.csv` |
| **Ore grade** | `build_ore_grade.py` (not a parse: it reads the finished ICSG and crude-ore feed runs; see the loop above) | `data/input/params/ore_grade/current/params.csv` + `parents.json` |

ICSG values are kt Cu: the parse stamps `Unit = 'kt'` and the ICSG feed's `valuation_map` reads it as
contained copper (CC), while BACI's and crude ore's `'kt'` is gross mass.

Three behaviours a reader should not have to discover from the code:

- **A row's [vintage](../GLOSSARY.md) decides precedence, but only across releases.** ICSG publishes the
  same series in successive yearbooks; a later vintage restates an earlier one, so rows sharing a key
  are resolved newest-wins. Two rows of *one* vintage sharing a key are two different streams folded
  together by a rename and are **summed**, not deduplicated
  ([ADR 0036](adr/0036-a-renamed-type-is-a-second-stream-not-a-restatement.md)).
- **A stock change is computed from levels, never read.** The yearbook readers return every
  [stock level](../GLOSSARY.md) ICSG prints; `process_icsg.py` differences consecutive levels of one
  series *within one vintage* into the [net addition to stock](../GLOSSARY.md) — never across
  vintages, and a blank year yields no change for itself or the year after. `USC` sums the
  consumer, merchant and government series and `MESC` every exchange at one location. A region
  that prints only a total — or a total its types contradict by more than `TOTAL_TOLERANCE_KT` —
  counts as producer stock (`PSC`), as ICSG's own summary tables count it, and a total books no
  change in the year it takes over from its types.
- **The BACI parse overrides its source's published quantity on flagged legs.** HS 740311 is
  ~99.99 % Cu, so its unit value *is* the copper price in the same release; a concentrate leg whose
  value-implied Cu fraction leaves the physical band is reconstructed from its intact value
  (`q = v / (P_cu · g_ref)`), and the inference is carried in σ through a sidecar. The
  reconstruction is two-sided: above the ceiling it only raises the mass, and far below the floor
  (leg < 0.02 in an exporter-year < 0.20, e.g. PNG's kilograms booked as tonnes) it only lowers it.
  Every flagged leg ships in `quantity_recon.csv` with its `side` so the override is auditable leg by
  leg ([ADR 0033](adr/0033-baci-quantity-contradicts-its-own-value.md)).

#### Math

##### Pedigree → coefficient of variation

Following Laner et al. (2016). Each data source carries five quality indicator scores $s \in \{1,2,3,4\}$.

**Reliability** (non-zero even at the best score):

$$\mathrm{CV}_\mathrm{rel} = \frac{a \cdot e^{\,b\, s_\mathrm{rel}}}{100}, \qquad a = 0.75,\quad b = 1.105$$

**All other indicators** (zero at score 1):

$$\mathrm{CV}_i = \frac{a_i \cdot e^{\,b\,(s_i - 1)}}{100}, \qquad b = 1.105$$

The coefficients $a$ and $a_i$ are in percent (Laner et al.); every CV in the code and the sidecars is a fraction, hence the division by 100. Sensitivity parameter $a_i$: not sensitive $= 0.375$, medium sensitive $= 0.75$, highly sensitive $= 1.5$; a `<Indicator>_sensitivity` row of the metadata sidecar sets it per indicator, and a feed without one is medium sensitive.

**Total CV** (quadrature sum — assumes independence across indicators):

$$\mathrm{CV}_\mathrm{tot} = \sqrt{\mathrm{CV}_\mathrm{rel}^2 + \mathrm{CV}_\mathrm{comp}^2 + \mathrm{CV}_\mathrm{temp}^2 + \mathrm{CV}_\mathrm{geo}^2 + \mathrm{CV}_\mathrm{other}^2}$$

##### Power-mean (Lp) uncertainty propagation

All Stage 1 / Stage 2 σ propagation steps share a single global power-mean (Lp) combiner with exponent $p \in [1.1, 1.5]$, default $p = 1.3$ (a Stage 1 propagation with $p < 1$ raises). For a list of contributions $\{x_i\}$:

$$\mathrm{Lp}(\{x_i\};\, p) \;=\; \left(\sum_i |x_i|^p\right)^{1/p}.$$

$p = 2$ recovers the legacy Gaussian-quadrature formulas exactly. Smaller $p$ weights large terms relatively less, which suppresses σ inflation in fan-in regimes where the per-source independence assumption is structurally violated. The exponent is a constructor kwarg on every consumer (`AggregationMath`, every `BaseImputer`, `ConstraintEngine`); init scripts pass the same value to all of them.

##### Concordance error propagation

The weight matrix $\mathbf{W} \in \mathbb{R}^{N_\mathrm{src} \times N_\mathrm{root}}$ maps source edges to root edges as a `scipy.sparse.csr_matrix`. The point estimate is

$$\mathbf{f}_\mathrm{root} = \mathbf{W}^\top \mathbf{f}_\mathrm{src}.$$

Uncertainty is propagated in **CV-invariant** form. For each root edge $j$, the normalized fan-in shares from per-source absolute contributions are

$$A_{ij} = \bigl|W_{ij}\, f_{\mathrm{src},i}\bigr|, \qquad \omega_{ij} = \frac{A_{ij}}{\sum_k A_{kj}} \quad\Bigl(\sum_i \omega_{ij} = 1\Bigr),$$

and

$$\mathrm{CV}_\mathrm{root}[j] \;=\; \mathrm{CV}_\mathrm{src} \cdot \left(\sum_i \omega_{ij}^p\right)^{1/p}, \qquad \boldsymbol{\sigma}_\mathrm{root}[j] \;=\; \mathrm{CV}_\mathrm{root}[j] \cdot |\mathbf{f}_\mathrm{root}[j]|.$$

For $p \geq 1$ the power-mean of normalized weights is at most 1, so the **diversification invariant** $\mathrm{CV}_\mathrm{root}[j] \leq \mathrm{CV}_\mathrm{src}$ holds for every root edge.

##### ROW pedigree penalty (optional, per feed)

When a feed sets `Row_penalty: TRUE` in its metadata sidecar, every **ROW-touching** root edge (`region_from` or `region_to` $=$ the caller's `row_region`, copper `"ROW"`) is propagated as if its `geographical_correlation` score were the worst value (4). This is a per-edge multiplier $\mathrm{cv\_root\_scale}[j] = \mathrm{CV}_\mathrm{tot}(\text{geo}{=}4)/\mathrm{CV}_\mathrm{tot}(\text{geo}{=}\text{baseline})$ applied to $\mathrm{CV}_\mathrm{root}[j]$, which is exactly equivalent to re-propagating those rows at `geographical_correlation = 4` (deterministic region mapping means a ROW root edge only receives fan-in from ROW source rows). Penalised edges are recorded in a `row_penalized` provenance mask (persisted in `result.npz`) and summarised in the run's `metadata.json`. Stage 2 applies the same geographic penalty — quadrature-added — to *imputed* ROW edges in the FlatPrior fallback. See [ADR 0003](adr/0003-row-geographic-pedigree-penalty.md).

#### Classes

- **`AccountingStructure`** ([acc.py](../src/pysuto/acc.py)) — root node/edge index, supply–use topology, per-edge bounds, structural edge masks (`acc.masks["supply" | "use" | "tradable" | "sb" | "cross_region"]`; `cross_region` is the edge scope of bilateral feeds, ADR 0014) consumed by `MassBalanceBuilder` / `FlatPriorImputer`. It binds the case's labels to the framework's **roles** ([ADR 0034](adr/0034-roles-are-the-frameworks-labels-are-the-cases.md)): every `SB` sector to a boundary role (`nature` / `secondary` / `final_demand`) and the two valuations to `content` / `gross`, declared by a `role` key in the acc spec (a `role` column on `root.ods`'s Sector_Entity and Valuation sheets). The library reads `acc.boundary_roles` (SB sector → `BoundaryRole`) and `acc.valuation_roles` (`.content` / `.gross`, the bound labels), never a label; `acc_store.save`/`acc_store.load` keep the roles and the rule tables, so a loaded structure carries the masks `__init__` built, `tradable` included.
- **`ConcordanceTable` / `WeightMatrix`** ([conc.py](../src/pysuto/conc.py)) — src→root edge mapping and the sparse CSR weight matrix. `ConcordanceTable.from_raw` is three steps: the maps step (raw rows onto root edges), the user-weights step and `apply_fan_policy` (`leg_filter`, `drop_unweighted_fans`, ADR 0008); `node_ids_of` ([acc.py](../src/pysuto/acc.py)) is the one frame-to-node-ids lookup.
- **`DataFeed`** ([feed.py](../src/pysuto/feed.py)) — base class owning a `weight_matrix`, pedigree scores and `F_src`; `WeightMatrix` is the persisted subclass (`save` / `load`).
- **`PedigreeScores` / `UncertaintyMixin` / `PropagationResult`** ([unc.py](../src/pysuto/unc.py)) — pedigree→CV computation and Lp / power-mean error propagation through `W`.
- **`DataFeedMetadata`** ([meta.py](../src/pysuto/meta.py)) — parses the Excel sidecar.
- **`DataFeedRegistry`** ([registry/feed.py](../src/pysuto/registry/feed.py)) — JSON index + per-feed metadata, pickle, and result.npz on disk.
- **`FeedSpec` / `run_feed` / `step_A,C,D`** ([feedpipe.py](../src/pysuto/feedpipe.py)) — `run_feed(spec, acc_id=…, data_dir=…)` builds one feed run from a `FeedSpec` (loaders, concordance policy, hooks; copper's three are in [copper_feed.py](../scripts/copper_feed.py); its labels are one `TradeLabels` record in [copper_labels.py](../scripts/copper_labels.py) and what its trade builders read from the inputs is in [copper_inputs.py](../scripts/copper_inputs.py)): read the registered inputs and the metadata sidecar → build concordance (`ConcordanceTable.from_raw`, with the spec's fan options) → assemble W → build `F_src` → apply + propagate → register + diagnostics. The `step_A,C,D` functions are its pieces; step B, the concordance, is the one `from_raw` call in `run_feed`, and `log_concordance_start` and `log_concordance_summary` log it for `run_feed` and the toy alike. A hook reads one frozen context (`WeightsContext` for `user_weights`, `PropagatedContext` for `post_propagate`) and returns what it adds; `run_feed` records the returned inputs in `parents.inputs`.

#### Key parameters

| Parameter | Default | Effect |
|---|---|---|
| `p` (power-mean) | `1.3` | Tail-weight in σ propagation; `p=2` ≡ Gaussian quadrature |
| pedigree scores | 1–4 per indicator | Map to CV via Laner et al. exponential |
| `allow_unmatched_edges` | `True` | Whether `feedpipe` tolerates source edges not in the concordance table |

#### Use case

Run Stage 1 on the toy case in [tutorial/01_datafeed.ipynb](../src/pysuto/tutorial/01_datafeed.ipynb).

#### Glossary detail, Stage 1

The glossary entries below keep their definition and their aliases to avoid. This section holds the detail they leave out; each block names its entry.

**Two mapping levels** ([GLOSSARY.md](../GLOSSARY.md))

- The concordance **variable map** (`variable_map` sheet) is *auxiliary-conditional* (e.g. on
  `Supply_Use`).
- It projects raw variables onto the source 8-tuple slots (`src_sector_from/to`, `src_entity_*`,
  `src_region_*`, `src_time`, `src_valuation`), so the *same* raw variable lands in a *different*
  endpoint depending on the auxiliary category (`Process` → producer/`from` for Supply rows, →
  consumer/`to` for Use rows). This is what **imposes directed supply-use structure** onto raw data
  that may be **production-based** (ICSG) rather than already supply-use shaped (BACI).
- Under Mapping 1, *raw-row aggregation* means that several raw rows resolving to the same source
  edge have their values **summed**. A single raw row resolving to *many* full-value source edges is
  **replication** (the anti-pattern below), not a valid shape.
- **Fan-out** and **fan-in** (below) live under Mapping 2.

**Unweighted fan** ([GLOSSARY.md](../GLOSSARY.md))

- A fan that degenerates to a single leg is an exact match, not an unweighted fan.
- Do not read "no imports" as "no weighting information": a fan weighted **all-domestic** because
  BACI observed the region and recorded no imports carries weights and is not an unweighted fan
  ([ADR 0018](adr/0018-import-free-fans-distribute-domestically.md)); the doctrine bites only where
  the split is genuinely uninformed.

**Qualifier fan** ([GLOSSARY.md](../GLOSSARY.md))

Other incoming edges of the consumer node are out-of-scope legs that the open (`"<any>"`) endpoint
would otherwise wrongly absorb — and onto which route-keyed weights of *other* products can bleed.

**Mapped self-trade** ([GLOSSARY.md](../GLOSSARY.md))

- Examples of a mapped self-trade: Hong Kong→mainland once both map to "China"; any small-country
  pair inside ROW.
- The edge scope of a bilateral feed drops rows resolving to domestic addresses ([ADR
  0014](adr/0014-bilateral-feeds-scoped-to-cross-region-edges.md)).
- Do not read a mapped self-trade row as a domestic observation: the china-matte case put 0.028 kt
  of gross mass next to 5,678 kt of copper content on one edge.

**Mirror duplicate** ([GLOSSARY.md](../GLOSSARY.md))

The decision rule is stated in [ADR 0014](adr/0014-bilateral-feeds-scoped-to-cross-region-edges.md).

**Reporting territory** ([GLOSSARY.md](../GLOSSARY.md))

- A feed may rename a territory mid-series (ICSG's `Taiwan` → `Taiwan, China` from 2013) or publish
  historical joint reporting under a joint label (`Belgium-Luxembourg` to 2013), so one territory
  wears two labels across the series and, in the handover year, two labels on the same cell.
- `ROW` is excluded from the same-territory test, being a bucket of 48 territories rather than one.
- The region map cannot express a label that means another territory in one **vintage** only: the
  2005 yearbook's `Congo` (parsed as `Congo Rep.`, Brazzaville in every later vintage) is DR Congo,
  so the ICSG clean step relabels it per vintage before the map applies ([ADR
  0032](adr/0032-one-territory-one-label.md), #85).
- A parse rule or a param study reading `values.csv` is computed before the region map is applied.
- A handover-year pair is one measurement republished, so adding the two doubles the cell, and a
  rule keyed on the label silently skips the territory whose two series are labelled differently
  ([ADR 0032](adr/0032-one-territory-one-label.md)).

**Vintage** ([GLOSSARY.md](../GLOSSARY.md))

- ICSG's vintages are the 1995, 2005, 2014, 2023 and 2025 yearbooks; BACI's are its annual releases.
- Two rows of one vintage sharing a key are two different streams of the same quantity: a source
  category folded onto another by a rename, such as ICSG's `Low-grade` smelter feed folded into
  `Primary`.
- Resolving a same-vintage collision as a restatement is wrong: one stream then silently replaces
  the other rather than adding to it, and which one survives depends on row order ([ADR
  0036](adr/0036-a-renamed-type-is-a-second-stream-not-a-restatement.md)).
- A vintage is not a time coordinate: it labels the publication, not the year observed; one vintage
  carries many observation years.
- The ICSG flow tables persist a vintage as the column `Year_loaded_from_file` (the yearbook's
  publication year, 2005, 2014, 2023 or 2025); it is the vintage, not a load date.

**Sector → entity is 1:1** ([GLOSSARY.md](../GLOSSARY.md))

- An open (`"<any>"`) sector does not determine an entity because an unclassified endpoint can match
  producers across several entities (e.g. a real `Flow` source *and* the `SB` system-boundary/import
  source).
- Concordance code must therefore make the entity `"<any>"` whenever its sector is `"<any>"`, not
  pin it to a concrete edge entity.

**System-boundary category (`entity_sub` on SB nodes)** ([GLOSSARY.md](../GLOSSARY.md))

- _Note:_ `FD` is structurally an SB-*output* (`entity_to == "SB"`) yet semantically belongs to the
  **use** side — a commodity consumed by final demand, with a real `Flow` commodity on its origin
  endpoint; only `Nature` and `SEM` are pure raw/secondary boundary crossings with no `Flow`
  endpoint.
- The phrase "boundary type" is ambiguous between this `entity_sub` class (Nature/SEM/FD) and the
  **sector** of the SB node (`CO`, `Slag`, `FU`, …, the finer per-commodity grain), so name the
  grain you mean.

**Observed zero** ([GLOSSARY.md](../GLOSSARY.md))

The ICSG feed gives one to a **non-producer**'s domestic concentrate leg at
trade-share weight 0, priced like the **net-stock seed** on the usage its fans distribute, and to
its own SX-EW output where ICSG reports none and no other input reports SX-EW there, priced at
ICSG's reporting resolution
([ADR 0024](adr/0024-fan-domestic-leg-bounded-by-own-production.md) amendments). A zero weight
in a producer, where imports exceed usage, is a residual, not an observation, and stays imputable.

**Concentration coefficient (`conc`).** ([GLOSSARY.md](../GLOSSARY.md))

- Examples of the Cu mass fraction of a sector's commodity, from the `conc` param: Cathode 0.9975,
  Anode 0.94, Matte 0.525, Concentrate 0.275.
- The `conc_<sector>_supply` relation enforces `CC = conc · Mass` on each node pair, so the two
  valuations of one edge are not independent.
- `Scrap` is one mixed-grade commodity with a single wide band `[0.40, 0.98]`, nominal 0.70, *not*
  two grade classes: two simultaneous hard bands on the one `Scrap/SB` node intersected to ∅ and
  collapsed all scrap ([ADR 0012](adr/0012-scrap-one-mixed-grade-commodity.md)).

**Smelter scrap · direct-to-refinery scrap.** ([GLOSSARY.md](../GLOSSARY.md))

- **Secondary smelter production** is blister/anode made from scrap; **secondary refined
  production** is refined copper made from scrap by *either* route.
- In fifteen countries the two published figures are identical and the direct route is nil.
  Direct-to-refinery scrap is also minus any imported anode the region refines beyond its primary
  output, which enters as anode trade (Austria, #63). **Direct melt** — scrap fabricators use
  without refining — is a third quantity, outside this model's boundary ([ADR
  0030](adr/0030-secondary-smelter-copper-enters-the-chain-once.md)).
- Since [ADR 0031](adr/0031-icsg-scrap-series-anchor-their-level-not-only-their-share.md) both
  inflows are stated to the model **twice**: as a **level** (a scrap level anchor, where ICSG
  reports one) and as a **share** (the `scrap_share` band, every region). Before it only the share
  existed.
- Booking secondary refined production as a second inflow beside smelter scrap enters the copper
  twice, and the anode anchor discharges the surplus by deleting concentrate. "Secondary" is not the
  model's SEM input class when ICSG means an output classification.

**Recovered vs in-situ grade.** ([GLOSSARY.md](../GLOSSARY.md))

- The recovered grade is `1/factor`, the raw S&P number.
- The model's `CO`/`Ore` **CC edges are in-situ** because they are production ÷ eff, matching the
  recipe's `(1−eff)` Tailings copper.
- The grade rows are region×year-resolved and owned by the `ore_grade` params, not the global `conc`
  family ([ADR 0015](adr/0015-in-situ-ore-grades-on-allocated-ore-basis.md)). The same artifact also
  owns the region×year×route **tailings** conc (`(1−eff)` recipe copper over the process
  Mass-balance residual, per MF/SXEW route — ADR 0015 amendment); the global `conctailingsuse` row
  is retired. On the allocated basis these are *not* physical mill-head grades (Australia ~2–3 % vs
  ~0.8 % head grade).
- Applying a recovered-basis grade to an in-situ edge is a systematic 1/eff error; so is citing
  these grades against literature head grades without converting.

**Concentrate grade.** ([GLOSSARY.md](../GLOSSARY.md))

- The one **global** row is 0.275, band [0.20, 0.35]. As a direct assay it may be read against
  industry figures (20–35 % Cu) as it stands.
- The grade is not region-resolved because, measured over the region-years whose books are
  physically possible, the between-region spread is 0.0117 against the 0.0375 σ the single row
  already declares, and the residual that looks like a regional grade is a gap in the recorded
  export **mass** ([ADR 0029](adr/0029-the-concentrate-grade-stays-global.md)).
- Where export mass is under-recorded, a region's implied `(P−U)/X` absorbs the missing tonnage and
  returns values (0.6–0.9, and negatives elsewhere) that are not grades at all.

**Grade band vs grade σ.** ([GLOSSARY.md](../GLOSSARY.md))

- The `ore_grade` grade rows therefore carry `unc_type = "sd"` with an explicit `value_sd` (ADR
  0028); tailings rows still use `min_max`. The other `unc_type` mode is `pedigree` (σ = nominal ·
  Laner total CV).
- Narrowing a `min_max` band when you only meant to move the wall is a mistake to avoid.

**Grade carried past the ore feed.** ([GLOSSARY.md](../GLOSSARY.md))

- The `crude_ore` feed ends in 2022; ICSG production ends in 2024.
- The carried grade has `src=carry` and a band of ±20 % instead of ±10 %; the NetworkImputer then
  derives the whole `CO→Mining→Ore→…` Mass chain from that year's production through the grade, and
  the scale totals and grade rows follow on their own.
- Running any Mass extrapolator *after* the network cascade is also to avoid: it fills the boundary
  leg only, leaves the chain behind it at flat-prior zero and drops its anchor rows.

**⚠ The grades in use are internal, not external.** ([GLOSSARY.md](../GLOSSARY.md))

- The external S&P factor series
  (`data/input/params/ore_grade/current/all_integrated_est_fac_2024-07-04.csv`) is the basis of
  `ore_grade` **v1** from 2026-05.
- It enters only as a fallback where ICSG production is absent (129 rows) — even though it carries
  real 2023 values for every region the carry-forward touches. Measured 2026-09-10: its *level*
  differs from the internal grade by up to ±8 % at the 2022/2023 seam (Mexico +7.6 %, Russia +6.0 %,
  Chile −2.7 %), its year-on-year *trend* by < 0.5 %. Using that trend for carried years
  (`g(t) = g(t−1)·factor(t−1)/factor(t)`) is an open, sub-percent option recorded in ADR 0023.
- Comparing the ore-grade series to the S&P factor without converting bases is wrong: `1/factor` is
  recovered-basis, the model is in-situ.

**Feed semantics — ICSG vs BACI.** ([GLOSSARY.md](../GLOSSARY.md))

- BACI trade is fully classified X→Y; it has no self-trade rows *at source* — but region folding
  creates **mapped self-trade** at root, so the feed is scoped to cross-region edges and never
  informs a domestic leg ([ADR 0014](adr/0014-bilateral-feeds-scoped-to-cross-region-edges.md)).
- A re-attributed leg is part observation, part inference, and carries the compounded σ ADR 0027
  defines.
- A per-edge ICSG-CC trade value is not a measurement: it is the national usage split across
  producers by the fan weights.

**Trade-share fan weighting** ([GLOSSARY.md](../GLOSSARY.md))

- A group whose imports the netting exhausted is **withheld** (left undistributed) rather than
  fanned all-domestic: its `Σ imports = 0` is constructed, not observed, so ADR 0018's condition
  does not hold.
- The split is computed in copper content via `conc`. The weighting applies only to the four
  **traded** ICSG-fanned sectors — Cathode, Concentrate, Anode, Matte. The residual also governs the
  **import-free** case: where BACI *observes* the consumer region (records any cross-region import
  into it; BACI 490 "Other Asia, nes" counts as Taiwan, [ADR
  0014](adr/0014-bilateral-feeds-scoped-to-cross-region-edges.md)), `Σ imports = 0` is a real
  observation of domestic sourcing and the residual `usage − 0 = usage` gives an all-domestic fan
  ([ADR 0018](adr/0018-import-free-fans-distribute-domestically.md)); where BACI is blind, zero
  imports carries no information and the fan stays undistributed. **The domestic leg is bounded by
  the region's own production** of the product for the sectors in `BOUND_DOMESTIC_SECTORS`
  (Concentrate; [ADR 0024](adr/0024-fan-domestic-leg-bounded-by-own-production.md)): where the
  residual exceeds what the region produced, the excess is spread over the import legs in BACI
  proportion (usage conserved) — a region cannot supply itself more than it makes, and the hard
  Flow-node balance enforces exactly that on the posterior. The bound applies only where the
  recorded imports can carry the remainder (`Σ imports ≥ residual − production`, legs at most
  doubled); import-free fans keep the ADR 0018 form and near-self-sufficient smelters (US 1997–2003)
  keep the residual, because their gap is ICSG-internal and spreading it fabricates imports instead.
- Do not read a large domestic leg as evidence of domestic mining: before ADR 0024 it was the
  BACI-vs-ICSG shortfall.

**Re-export (re-attributed leg)** ([GLOSSARY.md](../GLOSSARY.md))

- The two gross border crossings would be read by the accounting structure as two statements about
  *supply origin* — the second one false, since `h` produced nothing.
- The re-attributed volume is `T = min(X, I, max(R, E))` per (product, region, year) in `CC`, where
  `R = max(0, I−U)` is the use-side reading (imports above ICSG intake) and `E = max(0, X−P)` the
  supply-side one (exports above ICSG production).
- The two caps `T ≤ X` and `T ≤ I` are the safety property: a **producer** with thin ICSG coverage
  (Kazakhstan cathode — no imports) has `T = 0` however large `E` is and is never netted. See [ADR
  0027](adr/0027-re-exports-are-re-attributed-at-feed-time.md).

**Merchanting** ([GLOSSARY.md](../GLOSSARY.md))

- Both legs recorded: Switzerland concentrate, `I ≈ X`, no process.
- Inbound only: Zambia→Switzerland/Singapore/Luxembourg anode, `X ≈ 0`.
- Inbound-only legs stay gross and the QP keeps refusing them at the exporter's capacity
  ([`zambia-anode-phantom-trade`](rep/analysis_20260910_zambia-anode-phantom-trade.md)).

**Transit residual ledger** ([GLOSSARY.md](../GLOSSARY.md))

- The ledger is `reexport_ledger.csv`; its label is one of `pass-through`, `partial`,
  `ceiling-relabel`, `inbound-only[/no-process]`, `producer`, `icsg-gap`, `excluded-aggregate` (ROW
  is never a hub — an aggregate of 186 economies has no warehouse), `untouched`.
- The silent clip of the fan was `max(0, Σ imports − usage)`.
- The Rotterdam effect (imports a hub never re-exports on the record) genuinely cannot be
  re-attributed from BACI alone.

**Value-implied Cu fraction** ([GLOSSARY.md](../GLOSSARY.md))

- Refined cathode is ~99.99 % Cu, so its unit value *is* the copper price on that feed's own terms,
  and the ratio is what the product's recorded value implies about its recorded mass.
- The *quantity* is the field in doubt where the fraction leaves the physical band, because the
  value can be checked independently against production statistics.
- The fraction is not a grade — the same warning the **Concentrate grade** entry carries for
  `(P−U)/X`, and for the same reason. A fraction of 0.6–0.9 is not a 60–90 % concentrate; it is a
  statement that the recorded mass is two to three times too small ([ADR
  0033](adr/0033-baci-quantity-contradicts-its-own-value.md)).
- Do not flag a single leg inside a year whose *aggregate* fraction is in band: the aggregate is the
  level at which production statistics can license the claim, and lifting a leg below it fabricates
  mass. A leg an order of magnitude **below** the floor, in an exporter-year itself below the floor,
  is the opposite statement: the recorded mass is far more than the value buys, because the quantity
  is in the wrong unit or the leg is not concentrate (ADR 0033, Round Z amendment).
- Do not read 0.15–0.20 as a defect: a value is net of payables and treatment charges, so real
  concentrate sits there. Do not read a fraction ≪ 0.20 as a low grade.

**Exchange location** ([GLOSSARY.md](../GLOSSARY.md))

The feed has 16 exchange-location regions.

**Re-import** ([GLOSSARY.md](../GLOSSARY.md))

The dropped re-import volume is 467 kt CC over 1995–2024.

**ICSG aggregate row** ([GLOSSARY.md](../GLOSSARY.md))

An example is "Scandinavia" for Sweden, Finland and Norway until 2003.

**Handover year** ([GLOSSARY.md](../GLOSSARY.md))

For Scandinavia the handover year is 2004.

**`row` mask** ([GLOSSARY.md](../GLOSSARY.md))

The registered input mask is `data/input/mask/row/`.

**Lp / power-mean combine** ([GLOSSARY.md](../GLOSSARY.md))

The project default is `p = 1.3`; it damps fan-in σ inflation.

---

### Stage 2 — Aggregation & Imputation

**What this stage does.** Selects a set of registered feeds, aligns each feed's `F_root` and `σ_root` onto the common edge index, builds the inverse-variance weight matrix `Ω`, aggregates across feeds, and runs an ordered imputation pipeline to fill any edges still uncovered. Every fill is recorded in an `ImputationLog`.

**Inputs:** feed IDs (or `(feed_id, version)` tuples), registry.
**Outputs:** `AggregationResult` with `f_agg [N_r]`, `σ_agg [N_r]`, `Ω [N_f × N_r]`, `coverage [N_r]`, `ImputationLog`.

> Uses [power-mean (Lp) uncertainty propagation](#power-mean-lp-uncertainty-propagation) and [pedigree→CV](#pedigree--coefficient-of-variation) from Stage 1.

#### Math

##### Aggregation across $N_f$ feeds

After Stage 1, each feed $k$ has produced a root-edge observation vector $\mathbf{f}_k \in \mathbb{R}^{N_r}$ and a standard-deviation vector $\boldsymbol{\sigma}_k \in \mathbb{R}^{N_r}$. Entries are NaN for root edges not covered by feed $k$.

Stack:

$$\mathbf{F} \in \mathbb{R}^{N_f \times N_r}, \qquad F_{kj} = f_{\mathrm{root},k}[j] \quad (\text{NaN if not observed})$$

$$V_{kj} = \sigma_k^2[j], \qquad P_{kj} = 1/V_{kj} \quad (0 \text{ where } V \text{ is NaN or zero})$$

Normalised weight matrix (each column sums to 1):

$$\Omega_{kj} = \frac{P_{kj}}{\sum_{k} P_{kj}} = \frac{1/\sigma_k^2[j]}{\sum_{k} 1/\sigma_k^2[j]}$$

Aggregated flow vector as a single matrix operation:

$$\boxed{\mathbf{f}_\mathrm{agg} = \mathbf{1}^\top (\boldsymbol{\Omega} \odot \mathbf{F}) \;\in\; \mathbb{R}^{N_r}}$$

For each root edge $j$ this reduces to $f_\mathrm{agg}[j] = \sum_k \Omega_{kj} F_{kj}$. Aggregated uncertainty uses the Lp combine over the inverse-variance-weighted per-feed contributions:

$$\sigma_\mathrm{agg}[j] \;=\; \left( \sum_k |\Omega_{kj}\, \sigma_k[j]|^p \right)^{1/p}.$$

At $p = 2$ this reduces to $1/\sqrt{\sum_k 1/\sigma_k^2[j]}$. For $p \in [1, 2]$, $\sigma_\mathrm{agg}[j] \leq \max_k \sigma_k[j]$ always holds; the $\sigma_\mathrm{agg} \leq \min_k \sigma_k$ bound is exact at $p = 2$ only; at $p = 1.3$ it can be exceeded slightly ($\sigma = 1, 100$ gives $\sigma_\mathrm{agg} = 1.0018$). Edges covered by no feed remain NaN and are passed to the imputation step.

##### Imputation — parametric

A parametric `Fill` fills target edge $j$ from a source relation (a pair `Relation`, $m = 1$) as a linear combination of source edges $\{i_1, \dots, i_m\}$ with coefficients $\alpha_l$:

$$f_j = \sum_{l=1}^{m} \alpha_l \cdot f_{i_l}$$

The fill always uses bare $\alpha_l$ in the value. For a pair relation $b = r\,a$ (σ_param in ratio units, $\varepsilon$ the relative structural term), the σ of the filled edge is, since #148:

- **forward** (A→B, $f_b = r f_a$): $\sigma_b = \bigl( |r\,\sigma_a|^p + |f_a\,\sigma_\mathrm{param}|^p + |\varepsilon f_b|^p \bigr)^{1/p}$;
- **backward** (B→A, $f_a = f_b / r$): $\sigma_a = \bigl( |s(1/r)\,\sigma_b|^p + |f_a\,\sigma_\mathrm{param} / r|^p + |\varepsilon f_a|^p \bigr)^{1/p}$, with $s$ the [regularized sensitivity](#regularized-sensitivity) below, which caps σ amplification when $1/r \gg 1$ (the ore-grade-inverse case);
- **trade** seed (conc forward, Mass→CC, $r$ = conc): $\sigma_b = \bigl( |r\,\sigma_a|^p + |f_b\,\sigma_\mathrm{param} / r|^p \bigr)^{1/p}$, with no $\varepsilon$ term.

The parameter term $|f\,\sigma_\mathrm{param}|$ is the first-order image of the ratio's σ in flow units (a ratio-unit σ added to flow-unit terms would be dimensionally wrong). $\sigma_\mathrm{param}$ is the per-row σ from the params file (`Relation.sigma_param`; the relation's own `sigma` is the relative $\sigma_\mathrm{param}/|r|$ that Stage 3 uses); $\varepsilon$ encodes structural uncertainty in the relation itself.

##### Regularized sensitivity

The backward branch passes the inverse multiplier $\beta = 1/\alpha$ through:

$$s(\beta;\, q,\,\alpha_{\min}) \;=\; \frac{|\beta|}{\bigl(|\beta|^q + \alpha_{\min}^q\bigr)^{1/q}}.$$

Defaults: $q = 3$, $\alpha_{\min} = 0.05$. Behaviour:
- $|\beta| \gg \alpha_{\min}$: $s(\beta) \to 1$, so $s(\beta)\cdot\sigma_b$ cannot grow beyond $\sigma_b$.
- $|\beta| \ll \alpha_{\min}$: $s(\beta) \to |\beta|/\alpha_{\min}$ — a relative floor on the effective sensitivity.

##### Imputation — network recipe

The `NetworkImputer` traverses the graph and writes; every σ below is a closed form of [`NetworkSigma`](../src/pysuto/impute/network_sigma.py) (`source_total`, `product`, `primary`, `waste`, `balance`, `mass_twin`), which reads `f` and `sigma` and returns a value and σ, never writes, and is tested without the traversal. It closes a Process node's content (CC) balance with efficiency $\eta$ (σ_η, relative structural term $\varepsilon$): products $= \eta\,S$, waste $= (1-\eta)\,S$, $S$ the total input. $S$ and $\sigma_S$ come from the first branch that applies:

- **inputs** (every primary known, or the relaxed close of [ADR 0010](adr/0010-trade-first-seeding-of-bilateral-flow-process-inputs.md)): $S = \sum$ known primary + secondary + import legs, $\sigma_S = \mathrm{Lp}(\sigma_i)$;
- **product** (a product known): $S = f_P/\eta$, $\sigma_S = \bigl( |s(1/\eta)\,\sigma_P|^p + |S\,\sigma_\eta/\eta|^p \bigr)^{1/p}$;
- **waste** (the lone waste leg known): $S = f_W/(1-\eta)$, $\sigma_S = \bigl( |s(\tfrac{1}{1-\eta})\,\sigma_W|^p + |S\,\sigma_\eta/(1-\eta)|^p \bigr)^{1/p}$.

A missing product is then $f_P = \eta S$ with $\sigma_P = \bigl( |\eta\,\sigma_S|^p + |\sigma_\eta S|^p + |\varepsilon f_P|^p \bigr)^{1/p}$ (the $\sigma_\eta$ term only on the inputs branch); the waste leg is the same with $1-\eta$; a lone missing primary is the remainder $f_i = S - \sum_{j \ne i} f_j$ with $\sigma_i = \mathrm{Lp}(\sigma_S, \sigma_j, \varepsilon f_i)$. An eff-less stock-change leg gets $\sigma \ge$ `effless_stock_sigma`. A fill outside the structural bounds is clipped, and the network widens σ to the clip gap; the ledger's write clips the fill of every other imputer, writes the clipped value to the log row and array and leaves σ unchanged (the σ policy is open, #238).

##### Imputation — time

Linear interpolation between observations at $(t_a, f_a, \sigma_a)$ and $(t_b, f_b, \sigma_b)$ with gap $g = t_b - t_a$ and fractional position $\lambda \in [0,1]$:

$$f_j = (1-\lambda)\,f_a + \lambda\,f_b, \qquad \sigma_j = \bigl( |(1-\lambda)\sigma_a|^p + |\lambda\sigma_b|^p \bigr)^{1/p} \cdot \gamma_0^{\,g}$$

LOCF/NOCB at gap $g$: $f_j = f_a$, $\sigma_j = \sigma_a \cdot \gamma_0^{\,g}$. The multiplicative `gap_inflation` factor $\gamma_0$ grows σ with extrapolation distance. With an observation on one side only, `linear` carries the nearest one (logged as `time_linear`); `interpolate_only` forbids that carry. `method="mean"` is the unweighted mean of the window, $\sigma_j = \mathrm{Lp}(\sigma_i / n)$, with no `gap_inflation`; `min_obs` (the least observations the window must hold) is read by `mean` only.

##### Imputation — flat prior (final fallback)

For every residual NaN edge: $f_j = 0$, $\sigma_j = \mathrm{CV}(j) \cdot \mathrm{scale}(j)$.

**CV — coverage-aware per-mask interpolation.** The mask is the **first matching** of `supply` / `use` / `tradable` / `sb` (drawn from `AccountingStructure` edge masks); each mask carries a pair $(\mathrm{cv}_\text{lo}, \mathrm{cv}_\text{hi})$ in `flat_prior_cv.csv`, and the CV is interpolated by the **coverage density** of the edge's $(\text{sector\_from}, \text{region\_from})$ neighbourhood:

$$\rho(j) = \frac{|\{i \in (\text{sector\_from}, \text{region\_from})(j) \,:\, \text{coverage}[i]\}|}{|\{i \in (\text{sector\_from}, \text{region\_from})(j)\}|}, \qquad \mathrm{CV}(j) = \mathrm{cv}_\text{lo}[\mathrm{mask}(j)] + (\mathrm{cv}_\text{hi} - \mathrm{cv}_\text{lo})\,(1 - \rho(j))$$

Data-rich neighbourhoods (ρ ≈ 1) get the tight $\mathrm{cv}_\text{lo}$; data-poor ones get the loose $\mathrm{cv}_\text{hi}$. Unmatched edges fall through to `default_cv` with no density modulation. Legacy CSVs with a single `cv` column are still accepted (treated as $\mathrm{cv}_\text{lo}=\mathrm{cv}_\text{hi}$).

**scale — 3-level cascade.** Cascading fallback so an edge whose narrow group has no observed flow still receives a meaningful scale:

1. mean $|f_\mathrm{agg}|$ over $(\text{sector\_from}, \text{entity\_from}, \text{region\_from}, \text{valuation})$ — the original narrow group;
2. if (1) is empty, mean $|f_\mathrm{agg}|$ over $(\text{sector\_from}, \text{valuation})$ — broader fallback;
3. if (2) is also empty, the global median of finite, non-zero $|f_\mathrm{agg}|$.

Only finite, non-zero values count at every level, so upstream-imputed zeros never pull the scale to zero. The previous single-level rule collapsed σ to 0 on ~40 k copper edges, which then pinned them at $\sigma_a = 10^{-6}$ via the constraints-side floor (see [analysis_optim_const_copper_…_20260513_112419.md](rep/analysis_optim_const_copper_20260513_091054_65b9133e_20260513_112419.md)).

##### Stage 2 σ screens

Three functions of [impute/screens.py](../src/pysuto/impute/screens.py) run in the case's hooks around the cascade. They share one `ScreenContext`, built from `(acc, agg_result)` once per hook (the expanded edge index, coverage, the prior `f_agg` and the bilateral-gross mask), and `ScreenContext.set_sigma` is their only write to `sigma_agg`; the case supplies the sectors and thresholds. **Size damping** ([ADR 0017](adr/0017-size-damped-sigma-on-bilateral-trade-legs.md)): on covered bilateral Flow-origin Mass legs, $\sigma_e = \mathrm{cv}_e\, a_\mathrm{ref}^{1-\gamma}\, a_e^{\gamma}$ with $a_\mathrm{ref}$ the sector's median leg $|f|$ and the resulting cv capped at `cv_cap`. **Outlier-leg screen**: per (flow sector, exporter region, year), implied CC exports over covered production plus implied imports; a ratio above $k$ sets $\sigma = \mathrm{cv}\,|f|$ on the group's bilateral legs. **Contradicted-node screen** ([ADR 0019](adr/0019-contradicted-flow-nodes-lose-anchor-authority.md), after imputation): a Flow node whose outflow prior is below `K_CLOSE` $\times$ its inflow prior (`flow_node_balance.py`, shared with Stage 3's anchors) gets $\sigma = \mathrm{cv}\,|f|$ on its outflow edges.

#### Classes

- **`FeedCollector`** ([collector.py](../src/pysuto/collector.py)) — `.select([feed_id, ...])`, `.aggregate(p=…)`; reads its registry through the `FeedRegistry` protocol (`resolve`, `load_result`, `load_sidecar`; `DataFeedRegistry` satisfies it, a run without a sidecar raises); aligns each feed onto the common edge index and returns an `AggregationResult`.
  The collector treats an edge with $0 < |F_\mathrm{root}| <$ `min_flow_kt` as not covered, except an observed zero (#76); the driver passes `min_flow_kt = 0.01` for both valuations, read in the edge's own unit (kt for Mass, kt CC for content).
- **`AggregationMath`** ([agg.py](../src/pysuto/agg.py)) — vectorised $\Omega$, `f_agg`, `σ_agg` over the full `[N_f × N_r]` matrices.
- **`ImputationEngine`** ([impute/](../src/pysuto/impute/)) — orders an `.register()`-list of imputers; each imputer's `.prepare(acc_struct)` is called at registration so shared lookup structures only build once.
- **`BaseImputer`** ([impute/](../src/pysuto/impute/)) — ABC; subclass and implement `.writer_scope(acc)` (the edges it may write) and `.impute(ledger, step, acc)` to add a new fill method; `.prepare(acc)` and `.attach(agg_result)` are optional hooks.
- **`PriorLedger`** ([impute/ledger.py](../src/pysuto/impute/ledger.py)) — the one write path of the prior: every imputer writes through it, and it enforces no-overwrite, the imputer's declared writer scope and the edge bounds at write time, stamping imputer id and pass. A value outside its bounds is clipped at the write with a `UserWarning`, σ kept and the clipped value in the log row; `PriorLedger.bound(e, val, sig, widen_p)` is the one clip rule, and the network imputer calls it with `widen_p` to widen σ to the clip gap before its cv cap (#238 decides the σ rule). `ImputationEngine(strict_scope=True)` raises `ScopeError` on an out-of-scope write (the toy runs so); the default logs it at WARNING and drops it. A primary a relaxed recipe close counted as 0 (`assumed_absent`, ADR 0010) is refused silently to every later imputer except `FlatPriorImputer`, so `time_interp` and the other fills never write it (#312): the prior would hold both the close's 0 and the later value. The edge stays NaN until the flat prior writes its noisy zero.
- **`FillImputer`** ([impute/fill.py](../src/pysuto/impute/fill.py)) — one `Fill(source, rule, scope, id)` of the params relation source ([relation/sources.py](../src/pysuto/relation/sources.py): a params file read as pair `Relation`s `b − r·a = 0`; `rule` ∈ forward / backward / both) with its own σ rule. The **trade** fill is the conc source forward (Mass→CC) in the cross-region `Flow→Process` content scope: it seeds those **CC** import legs from their BACI **Mass** twin (`f_CC = conc·f_Mass`, method `trade_seed`); it runs **first** in the cascade so the network recipe gate can pool the covered legs (see [ADR 0010](adr/0010-trade-first-seeding-of-bilateral-flow-process-inputs.md)).
- **`NetworkImputer`** ([impute/network.py](../src/pysuto/impute/network.py)) — process-recipe traversal: closes each Process node's CC mass balance (`product = eff·Σinputs`, SEM waste, Mass twins) plus Flow-node balances; the permitted writer of same-region chain edges (its writer scope). Its σ rules live in [impute/network_sigma.py](../src/pysuto/impute/network_sigma.py) (`NetworkSigma`, `RecipeLegs`, `SourceTotal`; see *Imputation — network recipe*). A missing same-region primary blocks the forward fill; missing `Scrap` and missing cross-region imports count as 0 (see [ADR 0004](adr/0004-process-recipe-traversal-imputer.md), [ADR 0010](adr/0010-trade-first-seeding-of-bilateral-flow-process-inputs.md)).
- **`FillEntry` / `CascadeStep`** ([case.py](../src/pysuto/case.py)) — how a case declares its cascade as data (#136): `ImpSection.cascade` lists the entries in declaration order, each a `FillEntry(id, params_id, rule, sigma_rule, twin, scope)` (one `Fill` of a params relation source, built from the registered params file) or a `CascadeStep(id, build)` (the network); the knob `CASCADE_ORDER` is the order they run in and `ImpSection.terminal(ctx)` returns the terminal imputers. The imp sidecar records each entry's params id, param types, rule, σ rule and scope name (`stage_config["case"]["imp"]["cascade"]`), and each fill step's `source_path` (its step record). Writer scopes are enforced by the ledger, not by the entries being exclusive ([ADR 0004](adr/0004-process-recipe-traversal-imputer.md) amendment, [ADR 0011](adr/0011-one-edge-relation-shared-across-imputation-and-constraints.md)).
- **`TimeImputer`** — sliding-window temporal interpolation/extrapolation; `method ∈ {"linear","locf","nocb","mean"}`. Scoped to **same-region** edges in the copper driver: a bilateral trade leg absent in a year is a recorded zero, not a gap ([ADR 0026](adr/0026-bilateral-trade-legs-are-not-time-interpolated.md)); never a stock-change leg.
- **`ShareImputer`** ([impute/share.py](../src/pysuto/impute/share.py)) — the net-stock seed: a `Cathode→MESC` / `Cathode→USC` leg no feed reports is held at 0 with `σ = max(0.01·|co-located Cathode→FU flow|, 0.3 kt)`; terminal, before the flat prior ([ADR 0040](adr/0040-stock-change-legs-are-held-at-their-prior.md)). Its PSC share-transfer mode is pre-empted by the recipe and fires 0×; a PSC seed at 1 % of `CP→Cathode` was rejected on measurement ([ADR 0041](adr/0041-signed-edges-carry-no-one-signed-hard-band-and-are-seeded.md)).
- **`FlatPriorImputer`** — final-fallback flat prior keyed by `AccountingStructure` edge masks; register **last**.
- **`ImputationLog`** — per-edge provenance table: `edge_id`, `step`, `imputer_id`, `pass`, `method`, `source_edges`, `coefficients`, `f_before/after`, `sigma_before/after`, `description`, `param_id`, `relaxed`, `assumed_absent` (`f_before` / `sigma_before` are always NaN: a write only fills a NaN cell).
- **`AggregationResult`** ([agg.py](../src/pysuto/agg.py)) — dataclass holding `f_agg`, `sigma_agg`, `Omega`, `F`, `Sigma`, `feed_ids`, `coverage`, plus `imputation_log`, `imputation_metadata` and `flat_prior` (the edges the last-resort imputer filled) once imputation has run.

#### Key parameters

| Parameter | Default | Where | Effect |
|---|---|---|---|
| `p` | `1.3` | every imputer + `FeedCollector.aggregate` | Lp exponent |
| `q` | `3.0` | `FillImputer` (parametric σ rule) | Sharpness of backward-branch sensitivity knee |
| `alpha_min` | `0.05` | `FillImputer` (parametric σ rule) | Effective-sensitivity floor for inverse multipliers |
| `cv_cap` | `inf` | `FillImputer` | Optional hard cap on per-fill CV |
| `epsilon` | per params row | the source's `Relation` (`epsilon`) | Relative residual uncertainty added in quadrature |
| `window`, `gap_inflation` | `5`, `1.0` | `TimeImputer` | Look-back/forward range; per-step σ multiplier |
| `default_cv` | required | `FlatPriorImputer` | CV applied to edges that match no listed mask (no density modulation) |
| `cv_lo`, `cv_hi` (per mask) | from `flat_prior_cv.csv` | `FlatPriorImputer` | Tight / loose endpoints of the coverage-density interpolation `cv_lo + (cv_hi − cv_lo)·(1 − ρ)` |

#### Use case

Run Stage 2 on the toy case in [tutorial/02_aggregate_impute.ipynb](../src/pysuto/tutorial/02_aggregate_impute.ipynb).

#### Diagnostics

`AggDiagnostic` (post-aggregation, pre-imputation) and `ImpDiagnostic` (post-imputation per-step trajectories) live in [diag/](../src/pysuto/diag/). Both expose `.summary()` and `.plot(odir=...)`. `AggDiagnostic` snapshots copies of the aggregation at construction, so build it *before* `engine.run(...)` (imputation mutates `f_agg`/`sigma_agg` in place); one built afterwards would report the imputed arrays.

Both accept an optional `acc_struct=` argument so that diag panels can stratify per-edge quantities by year:

- `AggDiagnostic(agg_result, acc_struct=acc).plot(odir=...)` emits an additional `agg_root_by_year.png` — two panels (log10|f_root|, log10 σ_root) with viridis-coloured step-outline histograms per timestep and a year colorbar. Pools over all feeds.
- `ImpDiagnostic(agg_result, acc_struct=acc).plot(odir=...)` overlays the fully-observed year 1995's raw distribution as a black dashed reference curve on the F-root and CV panels of `imputation_steps.png` — the target shape that imputed steps should approximate. The CV panel uses a log10 axis with vertical reference lines at CV = 0.1, 1, 10, 100. The `imputation_timeseries.png` figure only renders an imputed × marker when the (from, to, valuation) series has ≥1 raw observation in [t-3, t-1] AND ≥1 raw observation in [t+1, t+3] — a defensive guard so non-bilateral fills (e.g. legacy locf/nocb) never appear.

Diag output filenames are plain plot names (`imputation_steps.png`, `agg_distributions.png`, …); the run id is already encoded in the parent folder (`data/proc/imp/<run_id>/diag/`).

#### Glossary detail, Stage 2

The glossary entries below keep their definition and their aliases to avoid. This section holds the detail they leave out; each block names its entry.

**val-coverage** ([GLOSSARY.md](../GLOSSARY.md))

- The `val_pct` column of the stats/coverage diagnostics reports val-coverage.
- A flat-prior fill is `0`, so is a real observed zero and a clipped-to-0 network fill, and the
  three are distinguished by the log method, not the magnitude.

**Bounds-clip (in-imputer) — `network_*_clipped` fill.** ([GLOSSARY.md](../GLOSSARY.md))

- The floor to the bounds keeps a negative residual (e.g. `Ore→SXEW = Mining→Ore − Ore→MF` in a
  region with little/no SXEW) from cascading and dragging downstream sums below their true values.
- A clipped network fill counts as real val-coverage because it is a network inference, and its low
  confidence lives in the widened σ, not in coverage.
- _Distinct from_: (1) the ledger's **write-time bounds clip**
  ([impute/ledger.py](../src/pysuto/impute/ledger.py)) which warns + clips *any* imputer's
  out-of-bounds fill, keeping σ — the in-imputer clip makes it a no-op for network fills; (2) the **σ-cap**
  (`_capped`, the `cv_cap` ceiling on σ — caps the *uncertainty*, not the value).

**Recovery efficiency (`eff`).** ([GLOSSARY.md](../GLOSSARY.md))

- The `(1 − eff)` complement is the residual that leaves as the **SEM** residual output.
- Smelting/CFR consume Scrap, so `product = eff·(primary + scrap)`. Both the imputer prior and the
  `eff` **ratio constraint** now pool that *same* set, so there is no longer an `eff·Scrap` gap
  between them — see [ADR 0005](adr/0005-pool-scrap-into-eff-constraint-and-stripping-ratio.md). The
  pooling is **declared explicitly in the eff params file** by the `agg` flag on the row (a reader
  sees it in the CSV), never inferred from code. The input-tier distinction is retained only for
  **NaN-propagation** in the imputer, *not* for what gets summed. There are **three** tiers (all
  pooled into `Σin`): **primary** (same-region Flow / SB-Nature inputs — a missing one *blocks* the
  forward fill while derivation is still possible; once the traversal has converged, a missing
  primary counts as 0 *provided ≥1 primary is known* — parallel technology routes such as CP's
  CER+CSXEW, where an underivable leg means the region lacks that route; a recipe with **no** known
  primary stays blocked, [ADR 0010
  amendment](adr/0010-trade-first-seeding-of-bilateral-flow-process-inputs.md)); **SEM-secondary**
  (`Scrap` — missing counts as 0); and **bilateral-import** (cross-region `Flow→Process` legs —
  missing counts as 0, non-blocking, [ADR
  0010](adr/0010-trade-first-seeding-of-bilateral-flow-process-inputs.md)). The same
  cross-region-as-0 rule applies to the Flow-node balance (a missing cross-region leg is counted as
  0, never written).

**Process recipe.** ([GLOSSARY.md](../GLOSSARY.md))

- **Mining and `CP` are the exceptions**: Mining has *no* `eff` row (eff defaults to 1.0, so CC is
  conserved CO→Ore) and its `WR` satellite output follows the **stripping ratio** (below) on Mass
  (`WR_Mass = stripping_ratio·Ore_Mass`), not the generic `(1−eff)·Σin` SEM-residual rule; `CP` has
  no `eff` row either, so the recipe writes its SEM output `PSC` — a **stock-change leg**, not a
  residual — as `0` on every unreported region-year, at `σ 0.3 kt` rather than the hidden hard pin
  `0 ± 0` it was until #36 (to be measured; [ADR
  0041](adr/0041-signed-edges-carry-no-one-signed-hard-band-and-are-seeded.md)).
- The recipe's **SEM residual-output** (Slag / Tailings / WR) is reached via a *supply* edge; `PSC`
  shares the `entity_sub` but is a stock-change leg. A **SEM secondary input** (Scrap) is reached
  via a *use* edge. Both carry `entity_sub == "SEM"`, and only the edge direction distinguishes the
  two roles.

**Trade-seed** ([GLOSSARY.md](../GLOSSARY.md))

- The trade seed is a forward fill of the conc relation source in the cross-region `Flow→Process`
  content scope; its method is `trade_seed`.
- The seeded value is `f_CC = conc·f_Mass`, through the source's twin reading.
- The trade-share fan distributes ICSG-CC by BACI geography at *feed* time, whereas trade-seed reads
  the BACI-Mass observation directly at *imputation* time so the network recipe gate can pool the
  covered import legs. Trade-seed's **writer scope** (below) is the cross-region `Flow→Process` CC
  edges; the `NetworkImputer`'s is the same-region edges.
- A trade-seed CC is not a new measurement: it is the conc twin of the BACI Mass observation.
- **A bilateral leg is never interpolated in time** ([ADR
  0026](adr/0026-bilateral-trade-legs-are-not-time-interpolated.md)): BACI is a *complete* matrix,
  so a route carrying no row in a year carried no trade, and the `TimeImputer` is scoped to
  same-region edges — a cross-region leg is neither a fill target nor an interpolation anchor. An
  absent bilateral cell is not a gap; before ADR 0026 the unscoped interpolator invented 9,215 Mass
  legs / 20,252 kt of trade, 75 % of which survived into the posterior.

**Prior σ (`σ_a`)** ([GLOSSARY.md](../GLOSSARY.md))

A **flat** σ is 10⁶ kt.

---

### Stage 3 — Constraint building

**What this stage does.** Translates the aggregated `f_agg` + `sigma_agg` into a sparse constraint matrix `G ∈ ℝ^(M×E)` with per-row right-hand side `c(t)` and uncertainty `σ_c(t)`, partitioned by `sense` (`eq` / `le`) and hardness. `G` is time-invariant; `c(t)` and `σ_c(t)` are assembled per timestep.

**Inputs:** `AggregationResult`, `AccountingStructure`, optional CSV files (sum / ratio / bound parameters).
**Outputs:** `ConstraintRun` with `G [M×E]`, `c(t) [M]`, `σ_c(t) [M]`, flow bounds `u`/`l [E]`, and a `row_meta` DataFrame describing each row.

> Uses [power-mean (Lp) uncertainty propagation](#power-mean-lp-uncertainty-propagation) from Stage 1.

#### Math

Five built-in constraint types populate rows of `G`:

| # | Type | Form | Cone | σ_c |
|---|---|---|---|---|
| 1 | Hard mass balance | $\sum_\text{in} a_i - \sum_\text{out} a_i = 0$ | Zero | 0 |
| 2 | Soft sum | $\sum_i \alpha_i a_i = c_k + \varepsilon_k$ | Free | user-specified |
| 3 | Soft ratio | $a_i - r \cdot a_j = \varepsilon_k$ | Free | from params CSV |
| 4 | Hard ratio bound | $a_i - r_u a_j \le 0$, $-a_i + r_l a_j \le 0$ | Non-neg | 0 |
| 5 | Hard lower bound | $-a_i \le -l_i$ for every edge with structural $l_i = 0$ | Non-neg | 0 |

**Type 1 (mass balance).** One row per balanced `(Flow|Process)` node × time pair, with `SB` (open-boundary) nodes excluded. Derived automatically from the `AccountingStructure`'s edge index and roles, restricted to one scope mask when the case names it (`MassBalanceBuilder(mask=…)`; copper's `massbal_scope`).

**Type 2 (soft sum).** σ_c modes: `sd` (absolute), `pedigree` (the caller's pre-computed value, static like `sd`), `fraction_of_flow` (fraction of node-flow magnitude from `f_agg`), `p_mean` (Lp combine over `_rhs_ids` σ_agg using the global Lp exponent). An unknown mode, or `p_mean` on a spec without `_rhs_ids`, raises. A case builds Type 2 through `SumConstraintBuilder.from_mask_anchor` only (mode `sd`; see below); `from_acc_struct`, `from_acc_struct_subentity` and `from_csv` are tests-only API, and `p_mean` / `fraction_of_flow` / `pedigree` are reachable only through them.

**Scale totals, anchors and the no-data σ anchor.** Copper's Type 2 rows are *anchors*: soft sums that pin the group-sum of a masked edge family to the model's own Stage-2 prior (`c = Σ f_agg`), built by `from_mask_anchor` with `σ_c = cv·|c|` and the families of [constraints/anchors.py](../src/pysuto/constraints/anchors.py): the supply and use **scale totals** per process / flow ([ADR 0006](adr/0006-scale-total-supersedes-external-control-total.md); cv by provenance, [ADR 0016](adr/0016-provenance-aware-sigma-on-scale-totals.md), loosened on contradicted nodes, [ADR 0019](adr/0019-contradicted-flow-nodes-lose-anchor-authority.md), with a reporting-resolution σ floor on feed-backed totals only, [ADR 0025](adr/0025-scale-totals-carry-the-feeds-reporting-resolution-as-a-sigma-floor.md)) and the **scrap level anchors** ([ADR 0031](adr/0031-icsg-scrap-series-anchor-their-level-not-only-their-share.md)). Two further Stage 3 mechanisms act on the edges, not on rows: the **no-data σ anchor** (`anchors.NodataAnchor`) replaces the global-median σ_a of flat-prior edges by a sibling-median scale, sparing the structurally determined sectors ([ADR 0013](adr/0013-no-data-flat-prior-anchor.md)), and the **flat-prior pin** (`pin_flat_prior_zeros`; `anchors.pin_mask`, `bounds.pin_to_zero`) sets `l = u = 0` on `ConstraintRun` for the feasibility probe; an optional prior box (`prior_box_k`, off in copper; `bounds.apply_prior_box`) tightens bounds to `a₀ ± kσ_a`. The cv of a scale total is one `anchors.ScaleTotalRule` (`anchor_cv`, `fabricated_cv`, `feed_share_observed`, `abs_floor`). `ConstraintEngine.run` orchestrates: it gates NaN, lifts σ_a (`_sigma_lift.SigmaLift`), applies the anchor, builds `G` and the per-year c / σ_c, lifts σ_c, partitions `G` (`partition.partition_G_by_time`), edits the bounds, then calls `validate.validate` (raises) and `validate.report` (logs). Their knobs are the UPPER_CASE fields of the case's Stage 3 section (copper: `scripts/copper.py`; values live there, not here).

**Type 3 (soft ratio).** $r$ is `value_nominal` from the params CSV; σ_c follows the three uncertainty modes (`sd`, `min_max`, `pedigree`) shared with the parametric fill. The same CSV file thus serves both stages. The mode states σ in ratio units; the builder carries it as the relative `σ_r = σ/|r|`, floors it at `sigma_rel_floor` and scales it to flow space by `max(Σ|a₀,num|, |r|·Σ|a₀,denom|, scale_abs_floor)` (a net-stock row, `stock_bound`, reads its half-band `value_max` as p95 ≈ 1.645 σ and scales by the throughput `Σ|a₀,denom|` alone; it needs a `value_max` and one valuation on both sides, else it raises) — see [GLOSSARY.md](../GLOSSARY.md) "Relative ratio σ". A row with `agg=true` is **set-scoped**: `RatioConstraintBuilder` pools every matched a-side edge against every matched b-side edge per `(region_to, time, valuation)` bucket into one soft row $\sum b - r\sum a = \varepsilon$ — used for the pooled recovery recipe `product = eff·(Concentrate/Matte + Scrap)` at Smelting/CFR (see [ADR 0005](adr/0005-pool-scrap-into-eff-constraint-and-stripping-ratio.md)).

**Build-time checks.** After assembly `validate.validate` raises `ValueError` on an impossible state: a `G` whose width is not the edge count or that references a column outside it, a hard row with σ_c ≠ 0 or a soft row with σ_c ≤ 0 (or non-finite) in any year, a flow with `u < l`, a builder whose per-year block has another row count than its static block; and `ConstraintUnitMixingError` on a row of a non-ratio type that mixes valuations. The mass-balance row count and the per-year uniformity of the ratio rows only log (`CHECK WARN`): a ratio template legitimately expands to a different row count in a year whose feed covers fewer edges. `FlowBoundsBuilder` raises on a structural `l > 0`, which no row would enforce.

**Type 4 / Type 5.** Hard inequalities, σ_c = 0. When a ratio-bound row sets `agg=true`, `RatioBoundBuilder` sums every matched a-side edge into one G row and every matched b-side edge into another, scoped per `(region_to, time, valuation)` bucket — used both for stock-change bounds (numerator/denominator summed over source regions per destination region; see `data/input/params/stock_bounds/current/params.csv`) and for the pooled eff bounds at Smelting/CFR. Bucketing on `region_to` keeps each process region's recipe separate. Since Round X the stock-change rows cover the producer stock change (`CP→PSC`) only: the user and exchange stock-change legs (`Cathode→USC`, `Cathode→MESC`) carry no row and are held at their prior by the Stage-2 net-stock seed σ, `max(0.01·|co-located FU flow|, 0.3 kt)`, because a signed leg with a loose σ is a sink for every contradiction of the cathode balance and a zero-centred row pulled the reported stock changes toward zero ([ADR 0040](adr/0040-stock-change-legs-are-held-at-their-prior.md)). Since Round Y the producer stock change is tied to its Mass twin by the cathode concentration row, and `RatioBoundBuilder` emits no one-signed hard band on any signed edge — such a band is satisfiable for a negative pair only at zero, which had kept every USC/MESC leg non-negative; seeding PSC like USC/MESC was measured and rejected ([ADR 0041](adr/0041-signed-edges-carry-no-one-signed-hard-band-and-are-seeded.md)).

**Prior regularisation.** Before persisting the `ConstraintRun`, the engine applies an Lp regularisation to both edge-level σ_a and free-cone row-level σ_c:

$$\sigma_a'[i] = \left( |\sigma_a[i]|^p + |\mathrm{CV}_a^\mathrm{min} \cdot a_0[i]|^p + |\sigma_a^\mathrm{floor}|^p \right)^{1/p}$$

$$\sigma_c'[k] = \left( |\sigma_c[k]|^p + |\mathrm{CV}_c^\mathrm{min} \cdot c[k]|^p + |\sigma_c^\mathrm{floor}|^p \right)^{1/p} \quad (\text{free rows only})$$

The engine's ten knobs are one required record, `constraints.engine.EngineKnobs` (the Lp exponent `p`, the four σ floors, `prior_box_k`, the no-data anchor's cv and spared sectors, the pin's switch and spared sectors): the case owns every value, and `ConstSection.engine_knobs()` is the one place that maps the section's UPPER_CASE knobs to it. A section that omits one of them raises `ValueError` when it is built, also after `--set`; the engine holds no default of its own for them (the sum builders and `ConstraintRun` still default `p` to `pysuto.lp.P_DEFAULT`) (copper's values are in `scripts/copper.py`). Hard rows keep σ_c = 0 unchanged. The $\mathrm{CV}^\mathrm{min}$ term *is* the relative floor (a misreading of an earlier REP claimed it was missing); the absolute floor is the numerical safety net.

**Ordering.** σ_a regularisation runs *before* `rows_at` propagates σ_a → σ_c via the Lp combine over the right-hand-side edges (the `p_mean` mode, tests-only API; `tests/copper/test_constraint_checks.py` pins the order), so the regularised σ_a flows into σ_c. This is deliberate: the relative term $\mathrm{CV}_a^\mathrm{min} \cdot |a_0|$ is a modelling claim about how tightly we believe σ_a, not a numerical guard, so it *should* propagate to σ_c. The absolute floor $\sigma_a^\mathrm{floor}$ is the actual safety net — once the FlatPriorImputer's 3-level scale cascade is in place (see Stage 2) it should essentially never fire on imputer-filled edges, so its presence does not distort downstream uncertainty propagation.

**Per-timestep deactivation of gated rows.** Every builder builds its block once (`build(acc)`); `emit` marks the sum rows, the soft ratio rows and the ratio-band rows *gated*. A `from_csv` sum row with wildcard or mixed `time` has `time=None` and is **rejected** when the engine partitions `G` by year (`partition_G_by_time` raises `ValueError`): such a row would sum edges across years and couple the per-year QPs. The engine stacks the blocks once (`concat_blocks`) and reads each year from the stack with `activation.rows_at(block, t, f_agg, sigma_agg)`: the block's prior rules first set the `c` / `σ_c` of their rows (`RatioSigma`: σ_r → flow space; `SumPrior`: the `fraction_of_flow` and `p_mean` modes), then every gated row whose `time` is another year is *deactivated* — a soft row by `c=0` and `σ_c = SIGMA_C_INACTIVE` (`1e10`), a hard `le` band row by `c = BOUND_C_INACTIVE`, which makes the inequality trivially satisfied. Mass-balance, flow-bound and hard-ratio equality rows are not gated: they are active in every timestep. The σ_c sentinel makes the row's objective contribution $(1/\sigma_c)^2 \approx 10^{-20}$ — effectively unenforced — without touching `G` or the cone structure. `Solver.solve_all` rebuilds the QP Hessian `P` per timestep so the per-t σ_c entries actually take effect (Clarabel's `solver.update(P=…, q=…, b=…)`).

#### Classes

- **`ConstraintEngine`** ([constraints/](../src/pysuto/constraints/)) — built as `ConstraintEngine(acc, storage_dir, knobs=section.engine_knobs())`; `.register(builder)` then `.run(agg_result, timesteps=…)`; persists to a `ConstraintRunRegistry`.
- **`BaseConstraintBuilder`** — ABC; subclass and implement `build(acc_struct)`, which returns one `ConstraintBlock` (`G` rows, `c`, `σ_c`, `row_meta`, and the `gated` / `rules` the year reads).
- **`MassBalanceBuilder`** — type 1 (auto-derived from `acc_struct`).
- **`SumConstraintBuilder`** — type 2; `.from_mask_anchor(...)` is what a case builds with; `.from_acc_struct(acc, sigma_fraction=…)` (auto-derived), `.from_acc_struct_subentity(...)` and `.from_csv(...)` (hand-written rows) are tests-only API.
- **`RatioConstraintBuilder`** — type 3 (`.from_csv(...)`).
- **`RatioBoundBuilder`** — type 4 (`.from_csv(...)`).
- **`FlowBoundsBuilder`** — type 5: one row `−a_i ≤ 0` per edge whose structural lower bound `acc.bounds.l` is 0 — every edge but the signed stock edges ([ADR 0039](adr/0039-flow-lower-bounds-are-enforced-in-the-qp.md)). Upper bounds and the Stage-3 zero pin produce no rows; they stay on `ConstraintRun.u/.l` for the feasibility pre-check.
- **`ConstraintBlock`** — internal container for one builder's rows.
- **`ConstraintRun`** — bundle of `G`, `row_meta`, `a0`, `sigma_a`, `u`, `l`, `timestep_data[t] = {"c", "sigma_c", "a_prior"}`. `row_meta` carries a uniform column set across all builders (`pysuto.constraints.naming.ROW_META_COLS`): `[constraint_id, type, variant, is_hard, sense, time, valuation, sector, region, entity, entity_sub, ratio_kind, bound_dir, num_*/denom_* (ratio numerator/denominator decode)]`. Every `constraint_id` follows the grammar **`{type}_{variant}_{specs}_{year}`** where `type ∈ {massbal, sum, ratio, bound}` and `variant` is the role within the family (`usefulsupply`/`subentity`/`supplytotout`/`usetotout`/`smelterscrap`/`directrefscrap`/csv-label for sum, `ratioeq`/`bound` for ratio, `lower` for bound, or a user `param_id`). The id is a unique **display key — never parse it; read the columns** (see [GLOSSARY.md](../GLOSSARY.md) §"Constraint identity"). The `time` column is the year the row belongs to (the final id token; set at spec construction by each builder); a wildcard-time CSV constraint gets `None` (id ending in `_na`) and is rejected by the partition. The engine stores a per-t partition `G_blocks[t]` / `edge_cols_by_t[t]` (persisted under `blocks/`) and raises if a row's non-zeros leave its own time bucket (the **no cross-time coupling** invariant) or its `time` is no year of the accounting structure, so no row is silently left out of every block; Stage 4's block solver consumes it to solve one ~30× smaller QP per year. `ConstraintRunRegistry.load` refuses a run without `blocks/`, a per-period `a_prior` or the `sense` column in the same way `OptimRunRegistry.load` refuses an opt run without `cols_t` / `rows_t`: one `ValueError` that names the run and the missing piece, and that says pysuto 0.1.1 reads the older format.
- **`ConstraintRunRegistry`** — disk layout under `data/proc/const/{run_id}/` (G.npz, row_meta.parquet, a0.npy, sigma_a.npy, u.npy, l.npy, `timesteps/t_{year}.npz`).

#### Key parameters

| Parameter | Default | Effect |
|---|---|---|
| `sigma_a_cv_min` | `0.05` | Relative CV floor in the σ_a Lp regularisation (`0.05·|a₀|`) |
| `sigma_a_abs_floor` | `1e-6` | Absolute numerical floor for σ_a (safety net; the FlatPrior scale cascade should keep this dormant) |
| `sigma_c_cv_min` | `0.05` | Relative CV floor for free-row σ_c (`0.05·|c|`) |
| `sigma_c_abs_floor` | `1e-3` | Absolute numerical floor for free-row σ_c |
| `p` | `1.3` | Lp exponent for σ_a / σ_c regularisation |
| `storage_dir` | `"data/proc/const"` | Registry root |

#### Use case

Run Stage 3 on the toy case in [tutorial/03_constraints.ipynb](../src/pysuto/tutorial/03_constraints.ipynb).

A `ConstDiagnostic` plot suite (in [diag/](../src/pysuto/diag/)) can be triggered via `ConstraintEngine.run(..., diag_plot=True)`.

#### Glossary detail, Stage 3

The glossary entries below keep their definition and their aliases to avoid. This section holds the detail they leave out; each block names its entry.

**Satellite flow** ([GLOSSARY.md](../GLOSSARY.md))

- The `massbal_scope` mask is the acc `masks.csv`.
- In copper the satellite flow is `Mining → WR` (waste rock), mass `k·Ore` from the stripping ratio,
  copper content zero; its mass enters Mining from nature without an input edge (unused extraction
  lies outside the crude-ore feed), so the reported PSUT does not balance Mining in gross mass by
  exactly the waste rock.

**Structural lower bound** ([GLOSSARY.md](../GLOSSARY.md))

- The lower bound of the signed stock-change edges is −1e6.
- Each `l = 0` row has type `bound` and variant `lower`.
- `ConstraintRun.l` is not the structural bound: Stage 3 overwrites it with the prior box and the
  **zero pin** (`l = u = 0` on no-data edges, [ADR 0013](adr/0013-no-data-flat-prior-anchor.md)),
  and those boxes, like every upper bound `u`, reach only the feasibility pre-check. Before ADR 0039
  no bound reached the QP, so `l ≤ a ≤ u` in older REPs and the README describes the probe, not the
  solve.

**Stock-change leg** ([GLOSSARY.md](../GLOSSARY.md))

- The structural lower bound of a stock-change leg is −1e6.
- For `PSC` an unreported year is priced at `± 0.3 kt` since #36 (to be measured; a seed at 1 % of
  `CP→Cathode` was rejected on measurement, [ADR
  0041](adr/0041-signed-edges-carry-no-one-signed-hard-band-and-are-seeded.md)).

**Net-stock seed** ([GLOSSARY.md](../GLOSSARY.md))

- The seed is held with `σ = max(0.01·|co-located Cathode(i)→FU(j) flow|, 0.3 kt)` — the same
  pricing as a feed-backed level ([ADR
  0040](adr/0040-stock-change-legs-are-held-at-their-prior.md)).
- The same seed on `PSC`, priced at 1 % of the region's `CP→Cathode`, was a sink (272 kt/yr
  absorbed) and is rejected on measurement ([ADR
  0041](adr/0041-signed-edges-carry-no-one-signed-hard-band-and-are-seeded.md)).
- The "throughput-scaled band" is the retired p95 pricing.

**Relative ratio σ (`σ_r`).** ([GLOSSARY.md](../GLOSSARY.md))

The row's σ is `σ_c = max(σ_r, floor)·max(Σ|a₀,num|, |r|·Σ|a₀,denom|, RATIO_SCALE_ABS_FLOOR)`, which
at a prior on the ratio is `σ·Σ|a₀,denom|`. The imputers read `σ` itself, and net-stock rows
(`r = 0`) scale `σ` off the throughput alone.

**Scale total** ([GLOSSARY.md](../GLOSSARY.md))

- The total is "kind-of-external" because the warm-start solve (`a₀ = f_agg` at t₀, `a_post(t−1)`
  after) never sees this fixed Stage-2 total.
- The **supply total output** is per process — its process→flow useful output; the **use total
  output** is per flow — Σ over all destinations incl. final demand.
- On a **degenerate (one-leg) fan** the prior group-sum coincides with the feed's own published
  number, and such a row then *does* add information — this is a consequence of the fan, not the ADR
  0006 mechanism (an external totals file reconciled in a separate pass). Groups are classified
  **fabricated vs feed-backed** (per `agg_result.coverage`) — but both keep the same tight cv:
  loosening fabricated groups was tried and rejected, because these rows double as the counterweight
  to the nodata zero anchors and loosening them collapses the interior chain ([ADR
  0016](adr/0016-provenance-aware-sigma-on-scale-totals.md)). σ_c carries an **absolute floor at the
  feeds' reporting resolution** (0.3 kt, the rounding σ of integer-kt ICSG/crude_ore values,
  Lp-combined with the cv term — [ADR
  0025](adr/0025-scale-totals-carry-the-feeds-reporting-resolution-as-a-sigma-floor.md)); it reaches
  totals below ~18 kt only, so a sub-kilotonne total is never priced to tens of tonnes.
- A **control total** has an *external* published number as its RHS — see README; that mechanism was
  removed by [ADR 0006](adr/0006-scale-total-supersedes-external-control-total.md).
- **Anchor** and **coherence soft-sum** are deprecated terms — see the **Control total** _Avoid_
  line. Do not read a scale total as only a prior-preservation device: on no-data subgraphs it is
  also what holds scale against the zero anchors (ADR 0016).

**Scrap level anchor** ([GLOSSARY.md](../GLOSSARY.md))

- The row exists only where a feed observed the level, which is what makes ADR 0025's σ floor
  unconditional for it. The anchor is needed because `Scrap` is an `SB` node: `Scrap→Process` edges
  are in neither output-total family, so before [ADR
  0031](adr/0031-icsg-scrap-series-anchor-their-level-not-only-their-share.md) the only statement
  about them was the `scrap_share` **band**, and a share band over a node with no throughput is
  satisfied trivially.
- An absent scrap-level row is an *unstated* level, and the edge keeps exactly the freedom it had.

**Contradicted flow node** ([GLOSSARY.md](../GLOSSARY.md))

- Because `σ_c = ANCHOR_CV·|c|` scales with the total, the *smaller* side is the cheaper anchor to
  satisfy, so the solver collapses the node to the smaller prior even when that side is the worse
  evidenced one (Russia Matte 1995: inflow 545 kt CC from ICSG concentrate use vs outflow 50.8 from
  an under-reported ICSG refining series ⇒ the smelting chain collapsed).
- The detection is outflow < `K_CLOSE`·inflow. Treating the node by stripping the **outflow** side's
  authority — σ on its covered edges and on its `usetotout` anchor — was tried and **rejected**: σ
  reprices a data contradiction without resolving it (ADR 0019).
- Anode exports are not an outlet for the node: they are produced *by* CFR *from* matte, so they
  raise the matte requirement rather than relieving it. See [ADR
  0019](adr/0019-contradicted-flow-nodes-lose-anchor-authority.md).

**Anchor placement** ([GLOSSARY.md](../GLOSSARY.md))

- ICSG smelter production ÷ `eff_Smelting` is the concentrate entering `Smelting` (one stage); ICSG
  refined production ÷ `eff_ER` is the anode entering `ER` (one stage). Dividing that same refined
  series by `eff_CFR·eff_ER` instead placed it two stages back, on the matte entering `CFR` — and
  thereby assumed every anode a region makes is refined at home, which is false for anode/blister
  exporters.
- Anchoring both sides of a hard-balanced node is the over-constraint [ADR
  0006](adr/0006-scale-total-supersedes-external-control-total.md) rejected: the balance already
  determines the second side, and double anchoring is the over-constraint. See [ADR
  0021](adr/0021-icsg-refined-production-anchors-anode-into-er.md).

**Node-scoped vs set-scoped constraint** ([GLOSSARY.md](../GLOSSARY.md))

- The collapse of a node to sector_region is sound because constraint rows are emitted over
  **concrete** nodes only (the `sector→entity` 1:1 invariant holds; open `<any>` sectors never reach
  a row).
- A **pair-scoped** `ratio` row renders each edge as full `from→to`, numerator over denominator,
  with `num_*`/`denom_*` populated.
- A **set-scoped** `ratio` row pools its edges per `(region_to, time, valuation)` bucket
  (`Σb − r·Σa`).
- A set-scoped row's identity rests on the `variant` plus `region`/`valuation` group-key specs
  (`num_*`/`denom_*` are null, exactly like a set-`sum`). A set-`sum` (a csv constraint grouped
  across nodes) spans **many** edges with no single node — its identity rests on the `variant` plus
  group-key specs; by contrast the `supplytotout` / `usetotout` **scale totals** — and the
  `smelterscrap` / `directrefscrap` **scrap level anchors**, which carry the *consuming* node — are
  node-`sum` rows and so carry populated `sector`/`region`.

---

### Stage 4 — Solver

**What this stage does.** Loads a persisted `ConstraintRun`, runs a per-period feasibility probe on the hard rows, and solves a σ-weighted QP per timestep. The work is split in two ([ADR 0042](adr/0042-stage-4-owns-the-model-a-qp-backend-solves-a-standard-form-qp.md)): the orchestrator `Solver` owns the model — it conditions σ, chooses the prior, and builds one neutral standard-form QP per period (`pysuto.qp.QPProblem`: `P`, `q`, equality rows, `≤` rows over `x = [a; ε]`, with every soft row realised as `G a − ε = c` there) — and an injected **QP backend** (`ClarabelBackend` in [clarabel_backend.py](../src/pysuto/clarabel_backend.py), the only module that imports `clarabel`) solves it and reports a neutral status, `solved`, `solved_inaccurate` or `failed`, beside its raw one. The orchestrator raises `RuntimeError` on `failed`, quoting the raw status; there is no fallback. The per-year prior is the conditioned `f_agg` slice (`prior_mode="cold"`, the default of the `Solver` class and of `python -m pysuto opt`) or the previous year's solution `a_0(t) = F_opt(t-1)` (`prior_mode="warm"`, opt-in). A serial run asks the backend to `reuse` its factorisation: `ClarabelBackend` then calls `solver.update(P=…, q=…, b=…)` on the previous period's instance when that period's `A` and the sparsity of `P` are identical (`P` itself is rebuilt each year because σ_c on free rows can vary), and otherwise builds a fresh one; a stalled solve on a reused instance is retried cold inside the backend.

**Inputs:** `ConstraintRun` run ID (loaded from `data/proc/const/`).
**Outputs per timestep:** `OptimResult` plus solver telemetry (`objective`, `iterations`, `solve_time_s`, `solver_status` — the neutral status — with `backend` and `backend_status`, and the backend's `convergence` dict and optional `iter_history`, whose columns the backend owns). The arrays are **year-local** slices; see [Per-t block solve & year-local persistence](#per-t-block-solve--year-local-persistence). Opt runs written before the split load with `solver_status` mapped (`Solved` → `solved`, `AlmostSolved` → `solved_inaccurate`) and `backend = "clarabel"`.

#### Math

##### The (P*) problem

$$\min_{\mathbf{a},\,\boldsymbol{\varepsilon}} \quad (\mathbf{a} - \mathbf{a}_0(t))^\top \Sigma_a^{-1} (\mathbf{a} - \mathbf{a}_0(t)) \;+\; \boldsymbol{\varepsilon}^\top \Sigma_c(t)^{-1} \boldsymbol{\varepsilon}$$

$$\text{s.t.} \quad \mathbf{G}\,\mathbf{a} - \boldsymbol{\varepsilon} = \mathbf{c}(t), \qquad a_i \geq 0 \;\; \forall i \in \mathcal{L}$$

| Symbol | Meaning |
|---|---|
| $\mathbf{a}$ | All flow values (one per root edge × time slice) |
| $\mathbf{a}_0$ | Prior — the conditioned `f_agg` slice of year $t$ (`prior_mode="cold"`, the driver default); under `"warm"` `f_agg` at $t=0$ and `F_opt(t-1)` for $t > 0$ |
| $\Sigma_a$ | Diagonal of σ_a² (regularised in Stage 3) |
| $\boldsymbol{\varepsilon}$ | Slack on free-cone rows; zero by construction on hard rows |
| $\Sigma_c(t)$ | Diagonal of σ_c²(t) on free rows; **may vary per timestep** (e.g. `SumConstraintBuilder` per-year row activation via `SIGMA_C_INACTIVE`; `fraction_of_flow` mode) |
| $\mathbf{G}$ | Constraint matrix from Stage 3 (time-invariant) |
| $\mathbf{c}(t)$ | Per-timestep RHS from `timestep_data[t]["c"]` |
| $\mathcal{L}$ | Edges whose structural lower bound `acc.bounds.l` is 0 — all but the signed stock edges; enforced as Type-5 rows of $\mathbf{G}$ ([ADR 0039](adr/0039-flow-lower-bounds-are-enforced-in-the-qp.md)). The upper bounds $\mathbf{u}$ and the zero pin reach only the feasibility pre-check |

##### Standard form

The orchestrator hands the backend $\min_x \tfrac12 x^\top P x + q^\top x$ s.t. $A_{eq}\,x = b_{eq}$, $A_{le}\,x \le b_{le}$ over $x = [\mathbf{a};\, \boldsymbol{\varepsilon}]$; `ClarabelBackend` maps the equality rows to `ZeroConeT` and the `≤` rows to `NonnegativeConeT` ($A x + s = b$, $s \in \mathcal{K}$). The transform:

$$P(t) = 2\begin{bmatrix} \Sigma_a^{-1} & 0 \\ 0 & \Sigma_c(t)^{-1} \end{bmatrix} \quad \text{(upper triangle only, CSC format)}$$

$$q(t) = \begin{bmatrix} -2\,\Sigma_a^{-1}\mathbf{a}_0(t) \\ \mathbf{0} \end{bmatrix}, \qquad A = \begin{bmatrix} \mathbf{G}_\text{free} & -\mathbf{I} \\ \mathbf{G}_\text{zero} & \mathbf{0} \\ \mathbf{G}_\text{nonneg} & \mathbf{0} \end{bmatrix}, \qquad b(t) = \begin{bmatrix} \mathbf{c}_\text{free}(t) \\ \mathbf{c}_\text{zero}(t) \\ \mathbf{c}_\text{nonneg}(t) \end{bmatrix}$$

Cone order: `ZeroConeT(n_free)` for the soft-equality residual rows (ε is a free decision variable; the row `Gx - ε = c` is itself an exact equality), `ZeroConeT(n_zero)` for hard balance rows, `NonnegativeConeT(n_nonneg)` for bound rows. `A` is time-invariant; `P(t)`, `q(t)`, and `b(t)` change per timestep — `P(t)` because $\Sigma_c$ on free rows may vary (e.g. `SumConstraintBuilder` deactivates rows of other years via `SIGMA_C_INACTIVE`), `q(t)` from the per-year prior $\mathbf{a}_0(t)$, `b(t)` from $\mathbf{c}(t)$. `solver.update(P=…, q=…, b=…)` refreshes them between timesteps while Clarabel reuses its solver state for $A$.

**Defects form** (`qp_variables="defects"`, driver knob `QP_VARIABLES`, which ships `"defects"`, as did the reference chain (`opt_20261119_130302_b20f0dba`); `"flows"`, the form above, is the opt-in; the class default is `"defects"` as well; #33). The same QP solved for the defect $\mathbf{d} = \mathbf{a} - \mathbf{a}_0(t)$: $x = [\mathbf{d};\, \boldsymbol{\varepsilon}]$, the same $P(t)$ and $A$, $q = \mathbf{0}$ and $b(t) = \mathbf{c}(t) - \mathbf{G}\,\mathbf{a}_0(t)$, so Clarabel's cost is $J$ itself instead of $J - \sum_i (a_{0,i}/\sigma_{a,i})^2$ (2015 of `const_20261019_170151_13460e94`: a constant of 1,288,065 against an optimal $J$ of 117,282). `F_opt` comes back as $\mathbf{a}_0 + \mathbf{d}$ and `objective` in the flows convention under both forms; Clarabel's relative gap is measured against its own cost, so the same `tol_gap_rel` is ≈ 10× tighter in absolute terms under the defects form. At feas/gap 1e-8 the defects form reached Solved in six probed years within 0.2 of a certified lower bound on $J$, where the flows form stopped 516–4,349 above it (`scripts/explo/issue33_conditioning_probe.py`, `docs/rep/figs/issue33/probe_const_20261019_170151_13460e94.csv`). Block path only; the feasibility pre-check has no σ-weighted cost.

##### Σ_a conditioning

To bound the condition number of $\Sigma_a^{-1}$, `Solver.conditioning.prior` (a `Conditioning`, the four floors as one value) floors and ceilings σ_a:

$$\text{floor} = \max(\sigma_a^\mathrm{floor,abs},\ \sigma_a^\mathrm{floor,rel} \cdot |a_0|), \qquad \text{ceiling} = \sigma_a^\mathrm{ceiling\_factor} \cdot \max_\mathrm{finite}\sigma_a$$

Defaults give ~12 orders of magnitude — fine for Clarabel with default static + dynamic regularisation.

##### Feasibility pre-check

Before solving, every requested period's hard subsystem (its hard equalities and `≤` rows plus its edges' bounds $l \le a \le u$) is solved as a pure feasibility QP (`P = εI`, `q = 0`) through the same backend, on the same thread pool as the solves. If the backend reports `failed`, `Solver` raises with a diagnostic that lists the top hard-row offenders of that period by residual. `FEASIBILITY_CHECK = "none"` skips the probe (a sweep point, #104; a failed period still raises in its own solve). The earlier first-year-only probe over the full multi-year `G` (≈ 7 min on copper whatever the linear solver or thread count) is gone.

##### Per-t block solve & year-local persistence

When the `ConstraintRun` carries a per-t partition (`G_blocks`, `edge_cols_by_t` — built in Stage 3 whenever constraints have no cross-time coupling), `solve_all` dispatches to `_solve_all_via_blocks`: each year is solved as an independent QP over only that year's edges (`cols_t`) and rows (`rows_t`), ~30× smaller than the global QP. Because the edge set partitions **disjointly by time**, every edge is solved exactly once — in its own year — and the complete `a*` is the disjoint union of the per-period slices. Under `prior_mode="warm"` the previous year's `F_opt` is carried into the next year's prior by edge template (`AccountingStructure.warm_start_gather`, so the const run must name an acc that loads: otherwise the run raises, there is no positional fallback; the chain follows the order of the requested `timesteps`, the first requested period taking the cold seed, so a subset or an unordered list chains as given); under `"cold"` every year starts from its own `f_agg` slice.

Each per-t `OptimResult` therefore persists **only that period's solved values**: `F_opt` over `cols_t` `[E_t]`, `residuals` / `c_star` over `rows_t` `[M_t]`, plus the `cols_t` / `rows_t` global-index arrays — with **no cross-year prior placeholders**. The legacy full-G path (empty `G_blocks`) was removed with ADR 0042: a constraint run without a per-t partition raises. `OptSolution.from_periods` ([optrun.py](../src/pysuto/optrun.py)) scatters the disjoint per-period slices into one complete `a*` / `residuals` / `c_star` once, so every diagnostic (and the mass-balance residual) reads the true, placeholder-free solution; a stored opt run whose period lacks `cols_t` / `rows_t` raises on load (`OptimRunRegistry.load`; `a_prior` is required too), and no diagnostic reads a full-vector result.

##### Parallel solve

Under `prior_mode="cold"` no period reads another period's optimum, so with `n_workers > 1` the periods are solved concurrently on a thread pool (`min(n_workers, periods)` threads), each period in its own backend call (so its own Clarabel instance); the results come back in period order and are bit-identical to solving each period on its own. A warm run is a chain, so `n_workers > 1` with `prior_mode="warm"` raises. `ClarabelBackend` pins Clarabel's linear solver (`direct_solve_method`, default `"faer"`) to one thread for every solve, probe or period, serial or parallel: on the copper period QPs multi-threaded faer was slower than one thread and gave the same answer, so the cores go to the periods instead (#70). Reusing the KKT factorisation is a serial-only feature; a parallel solve factorises each period on its own. The first failed period cancels the periods not yet started and raises naming every period that failed. The per-period probes run before any period solve. The sidecar records `n_workers`, `qp_variables`, `backend` and `backend_settings` (and, under their earlier names, `max_threads` and `direct_solve_method`) in `stage_config` and the wall-clock of the probe plus the period solves as `stage_summary.solve_wall_s`. On copper (30 periods, 8 cores) Stage 4 took ≈ 12 min before the per-period probe: the first-period full-`G` probe ≈ 7 min, the period solves ≈ 3.3 min, and persisting the run plus rendering its diagnostics ≈ 1 min (the per-period probe has yet to be timed on copper, #56). The pre-#70 serial solve, with multi-threaded faer, spent ≈ 31 min on the period solves; with one faer thread the periods sum to ≈ 24 min, so the thread pinning and the concurrency share the gain. Every period is bit-identical to the pre-#70 solve (#71: `opt_20261014_132742_1635b787` against `opt_20261012_122124_40b1b370`).

#### Classes

- **`Solver`** ([solver.py](../src/pysuto/solver.py)) — `Solver(backend, …)`: `.load_run(run_id)`, `.feasibility_check(period)`, `.solve_all(run_id, timesteps=…, feasibility_check=…)`, `.persist(run_id, results, output_dir, …)`. It imports no numerical solver.
- **`PeriodQP`** ([period.py](../src/pysuto/period.py)) — one period's rows and edges of the `ConstraintRun`, selected once, with σ_a and the soft rows' σ_c conditioned once through `Conditioning`: `.formulate(a_prior=None)` gives a `PeriodProblem` (the neutral QP `.qp`, and `.read_back(x, objective)` → `PeriodSolution` with `F`, `eps`, `c_star`, `residuals` and the flows-form `objective`), `.probe()` the feasibility-only QP, `.explain_infeasible(x)` the worst hard rows, `.score(F, a_prior=None)` the objective split behind `Solver.objective_at`. `row_layout` (the QP row order: soft equalities, hard equalities, `≤` rows) and `free_rows` (the soft rows, which the solver diag reads as well) live beside it. The module imports no solver and no backend.
- **`QPProblem` / `QPResult` / `QPBackend`** ([qp.py](../src/pysuto/qp.py)) — the neutral period QP, a backend's answer (`x`, neutral `status`, `raw_status`, `iterations`, `solve_time_s`, `objective`, optional `info` and `iter_history`) and the protocol `solve(problem, reuse, verbose)`, `name`, `settings`.
- **`ClarabelBackend`** ([clarabel_backend.py](../src/pysuto/clarabel_backend.py)) — Clarabel behind that protocol: tolerances, reduced tolerances, `max_iter`, `direct_solve_method`, `max_threads`, factorisation reuse, cold retry, iteration history (`ITER_DTYPE`).
- **`OptimResult`** ([solver.py](../src/pysuto/solver.py)) — per-timestep dataclass: `F_opt`, `eps_opt`, `c_star`, `residuals`, `objective`, `iterations`, `solve_time_s`, `solver_status`, `convergence`, optional `iter_history`, `backend` / `backend_status`, plus the required `cols_t` / `rows_t` (the global indices the year-local `F_opt` / `residuals` slices live on).
- **`OptRun` / `OptSolution` / `load_opt_run`** ([optrun.py](../src/pysuto/optrun.py)) — one opt run as the diagnostics read it. `load_opt_run(opt_run_id, opt_dir=…, const_dir=…)` follows the opt sidecar to the const parent and the recorded `Conditioning` and returns an `OptRun`; `OptRun.from_results(results, const_run, conditioning)` builds the same value from the live `Solver.solve_all` results. `OptRun.solution` is an `OptSolution`: `periods` (the year-local `OptimResult` per period, untouched) and the assembled `F`, `c_star` `(M,)`, `residuals` `(M,)`. `SolverDiag`, `SolverStatsDiagnostic` and `ProblemStatsDiagnostic.from_opt_id` take or load an `OptRun`; none branches on the shape of a result.

Solver diagnostics live in [diag/](../src/pysuto/diag/) (`SolverDiag`, 12 figures: solver health and per-iteration convergence traces, the objective decomposition Σz² per family, objective share by sector key and by identity with z-profiles, sector totals with retention, and the prior-vs-posterior rocket — the module docstring is the catalogue; `plot(regions=[…])` restricts a portfolio to one region). `plot()` also writes `ranking_<family>.csv` (identity rankings by objective share) and `provenance.md`; `SolverStatsDiagnostic` writes the per-year `edges_<year>.csv` / `constraints_<year>.csv` on demand (`python -m pysuto solver-stats <opt_run_id> --data-dir <dir> --years …`; the solver drivers write only the rankings) from the same all-years frames the figures read, so tables and figures agree by construction. Posterior uncertainty (`σ_a*`, confidence intervals) is produced by [Stage 5](#stage-5--posterior-uncertainty-propagation) (`KalmanUncProp` in [uncprop.py](../src/pysuto/uncprop.py)).

#### Key parameters

| Parameter | Default | Effect |
|---|---|---|
| `backend` | required | The QP backend that solves each period (`ClarabelBackend`; the driver builds it from its knobs) |
| `const_dir` | `"data/proc/const"` | Where `Solver` looks up `ConstraintRun`s |
| `opt_dir` | `"data/proc/opt"` | Where `persist` registers the opt run |
| `acc_dir`, `input_dir` | `"data/proc/acc"`, `"data/input"` | A warm run loads the const run's acc from `acc_dir` and checks its build against the acc registry under `input_dir` |
| `prior_mode` | `"cold"` | `"warm"` chains `a_prior(t) = a*(t−1)`; `"cold"` seeds every period from its own `f_agg` slice. The driver's `--prior-mode` defaults to `cold` too |
| `sigma_a_floor_abs` | `1e-8` | Absolute σ_a floor (Σ_a conditioning) |
| `sigma_a_floor_rel` | `1e-5` | Relative σ_a floor (× $|a_0|$) |
| `sigma_a_ceiling_factor` | `1e5` | Ceiling = factor × max finite σ_a |
| `sigma_c_floor` | `1e-9` | σ_c floor for free rows |
| `solve_all(feasibility_check=)` | `"all"` | Argument of `solve_all`, not a constructor parameter. Feasibility pre-check scope: `"all"` (one probe per period) or `"none"` (sweep points; a failed period still raises); `"first"` and the old bool `feasibility_check_first_only` are gone (ADR 0042) |
| `verbose_first_solve` | `True` | Ask the backend for its own log of the first period's solve (serial solve) |
| `n_workers` | `1` | Periods probed and solved concurrently (cold only); the driver sets `N_WORKERS = os.cpu_count()` |
| `qp_variables` | `"defects"` | Decision variables of the period QP: the defects `a − a_0` (same QP, `q = 0`), or the flows (`"flows"`); the driver's `QP_VARIABLES` is `"defects"` too |

`ClarabelBackend` parameters: `tol_feas` / `tol_gap_abs` / `tol_gap_rel` (`1e-8`), `reduced_tol_*` (Clarabel's defaults unless set), `max_iter` (`200`; the driver's `MAX_ITER` is `2000`), `direct_solve_method` (`"faer"`), `max_threads` (`1`), `capture_iter_history` (`True`).

#### Use case

Run Stage 4 on the toy case in [tutorial/04_solver.ipynb](../src/pysuto/tutorial/04_solver.ipynb).

#### Glossary detail, Stage 4

The glossary entries below keep their definition and their aliases to avoid. This section holds the detail they leave out; each block names its entry.

**Parallel solve** ([GLOSSARY.md](../GLOSSARY.md))

*Example.* "Why does the 1995 file's mass balance look enormous?" — "That's a
pre-fix block run: the file holds 1995's **period slice** plus **cross-year
placeholders** for every other year, and the residual was taken over the full
`G`. Re-solve and it stores only the period slice; the **complete `a***`** is
reassembled by the diag when it needs the whole picture."

**a_prior (warm-start prior)** ([GLOSSARY.md](../GLOSSARY.md))

- Under `prior_mode='warm'` the prior is aligned by **edge template** `(from_id, to_id, valuation)`
  since each year occupies disjoint global columns.
- The prior is stored as the per-period cold seed on `ConstraintRun.timestep_data[t]["a_prior"]` and
  as the *actually-used* prior on `OptimResult.a_prior`; `ConstraintRun.a_prior_global` reconstructs
  the global cold prior.
- _Historical bug_: the block path once wrote the carry-forward into the same disjoint columns it
  read, so the warm chain was a silent no-op and every year fell back to `f_agg` — see [ADR
  0009](adr/0009-warm-start-prior-chain.md).

**Residual** ([GLOSSARY.md](../GLOSSARY.md))

- The hard mass-balance maximum of the residual per year is the middle panel of SD-R-11.
- On a soft (free) row the residual is `= ε`, the slack — see `docs/architecture.md` Stage 4,
  "Standard form" → Cone order: `Gx − ε = c`.
- Reading a large-negative residual on a `nonneg` bound as a violation was a misread that once
  produced a phantom "inverted bound" diagnosis.

**Forced vs discretionary deletion** ([GLOSSARY.md](../GLOSSARY.md))

- Copper leaves a mine node only as domestic smelter intake `U` or as export mass `X` times a grade
  the hard cone caps at 0.35, so `cap = 0.35·X + U` bounds its discharge and `Σ max(0, P − cap)` is
  **forced** — arithmetic, not optimisation.
- Where `P` is phantom — production the source never had — deleting it is the *correct* answer, and
  the repair is to remove the input rather than loosen the constraint ([ADR
  0035](adr/0035-the-yearbooks-label-is-not-on-the-row-it-owns.md)).
- Do not read a forced term larger than the realised deletion as a contradiction: `cap` is evaluated
  at prior-level intake, and a region that substitutes scrap or imported anode escapes a ceiling the
  formula cannot see.

**Constraint table (prior/post)** ([GLOSSARY.md](../GLOSSARY.md))

- The files are `constraints_prior_<year>.csv` at the constraint stage (`ConstStatsDiagnostic`) and
  `constraints_<year>.csv` at the solver stage (`SolverStatsDiagnostic`).
- `residual` and `z = residual/σ_c` (ranked by **objective share** in SD-R-13 / 14 / 15b-c) are the
  *stage's achieved* residual — `lhs_prior − c` at the constraint stage, `lhs_post − c` (= the slack
  `eps` on a soft row) at the solver stage; `z` is NaN on hard rows (`σ_c = 0`). A large `|z|` is
  not a failure on its own: a soft row is *meant* to absorb disagreement; `|z|` just measures it in
  units of the row's tolerance `σ_c`.
- The hard residual lives in `OptimResult.residuals` (frame column `resid_solver`). Do not use an
  unqualified `lhs` column: the files qualify every LHS as `lhs_prior` / `lhs_post` so no column
  changes meaning between stages. _Note_: `ConstDiagnostic` plots the same prior quantity under the
  opposite sign (`eps0 = c − G·a0`); the table follows the reserved `G·a − c` sign.

**Objective share** ([GLOSSARY.md](../GLOSSARY.md))

- `SolverDiag` ranks the shares per identity over all years: SD-R-13 by sector key, SD-R-14 top
  identities, SD-R-15 z profiles, tabulated in `ranking_<family>.csv`; there are three families:
  edge defects, sum-row residuals (`type = sum`, all soft), soft-ratio residuals (`type = ratio`,
  free cone).
- _Region share_: a region's share of one family's `Σz²`, tabulated per region and per region-year
  in `objective_share_by_region.csv`; an edge belongs to its region when both ends sit in it, a sum
  row to its `region`, a pair-scoped soft ratio to its numerator's region, and anything spanning
  regions (bilateral legs) or naming none (world totals) to the bucket `multi`.

**Identity (cross-year)** ([GLOSSARY.md](../GLOSSARY.md))

The identity of a row is `(variant, sector, region, valuation, …)` node-scoped, the
`num_*`/`denom_*` endpoints pair-scoped, `(variant, region, valuation)` set-scoped, with
`sense`/`bound_dir` telling a pair's soft row from its two band rows.

**Retention** ([GLOSSARY.md](../GLOSSARY.md))

- Name the category: a sector, a node, a region or an SB class.
- The per-sector, per-year retention is the second row of SD-R-08, SD-R-09 and SD-R-10.
- On a signed category whose prior sum is near zero (`MESC`, `USC`, `PSC`) the ratio is undefined,
  so quote the mass moved `Σ|a* − a_prior|` beside it.

**Cone** ([GLOSSARY.md](../GLOSSARY.md))

`ConstraintRunRegistry.load` refuses a `row_meta` without `sense`.

**Sink** ([GLOSSARY.md](../GLOSSARY.md))

The exchange-location `MESC` legs at σ ≈ 553 kt were a sink (Round X).

**Defect** ([GLOSSARY.md](../GLOSSARY.md))

The row-level table is `edges_<year>.csv`, with the columns `defect` / `defect_abs` / `z`.

---

### Stage 5 — Posterior uncertainty propagation

**What this stage does.** Loads a persisted Stage-4 `OptimRun` plus its upstream `ConstraintRun`, then computes the marginal posterior standard deviation `σ_a*(t)` and a Gaussian `(1-α)` confidence interval per edge × timestep. Each year of the `ConstraintRun`'s per-period partition (`G_blocks`; a run without it raises) is reduced to the QP's active set at `a*` and the contraction is read off a QR of that year's whitened system (one `PosteriorSystem` per year; [Marginal diagonal](#marginal-diagonal)); `S = G·diag(σ²_a)·Gᵀ + diag(σ²_c(t))` is never formed.

**Cold opt runs only.** The years are separate QPs and their posteriors add without covarying. An opt run solved with `prior_mode = warm` chains them (`a_prior(t) = a*(t−1)`), which Stage 5 does not model: it linearises each year with the prior fixed. It logs a warning on such a run and records `prior_mode` in the sidecar's `stage_config`; the reference chain is cold.

**Inputs:** `opt_run_id` (Stage 4 output; the upstream `const_run_id` is discovered from its sidecar).
**Outputs:** `UncPropResult` with `per_timestep[t]` holding `sigma_a_star`, `lower`, `upper` and `diagnostics` (a `PeriodDiagnostics` record). These arrays are **year-local** (over `cols_t`, matching the Stage-4 `OptimResult`) and carry `cols_t`. Each year also stores its active set at `a*`: `bound_active` and `lower_bound` (over `cols_t`; `lower_bound` is the bound row's `l`, NaN without one) and `keep` (over the year's rows: the rows of `S(t)`). The stats diag reads them and never recomputes them; a run stored without them (written before they existed) is refused by the diag with a request to re-run Stage 5.

> Uses the same σ-conditioning rules the solver applied (see [`_conditioning.py`](../src/pysuto/_conditioning.py)) so that the posterior is mathematically consistent with the `a*` returned by Stage 4.

#### Math

##### Closed-form posterior covariance (Approach A)

For the reconciliation QP with prior $a_0 \sim \mathcal{N}(\bar a_0, \Sigma_a)$, soft RHS $c_s \sim \mathcal{N}(\bar c_s, \Sigma_c)$, hard equalities $G_h a = c_h$, and slack ε on the soft block:

$$\min_{a,\varepsilon}\ \tfrac{1}{2}(a - a_0)^\top \Sigma_a^{-1}(a - a_0) + \tfrac{1}{2}\varepsilon^\top \Sigma_c^{-1}\varepsilon \quad \text{s.t.}\quad G_h a = c_h,\ G_s a + \varepsilon = c_s.$$

Stacking $G = [G_h;\, G_s]$ and $\Sigma_c^{\mathrm{full}} = \mathrm{blkdiag}(\mathbf{0}_{m_h},\, \Sigma_c)$, the interior KKT system collapses to

$$\boxed{\;\Sigma_{a^*} = \Sigma_a - \Sigma_a G^\top S^{-1} G \Sigma_a, \qquad S = G\Sigma_a G^\top + \Sigma_c^{\mathrm{full}}.\;}$$

##### Marginal diagonal

For diagonal $\Sigma_a = \mathrm{diag}(\sigma^2_a)$, the per-edge variance reduces to

$$\boxed{\;\sigma^2_{a^*,i}(t) = \sigma^2_{a,i}\,\big(1 - \sigma^2_{a,i}\,\|L(t)^{-1} g_i\|_2^2\big), \quad S(t) = L(t)L(t)^\top, \quad g_i = \text{col}_i(G).\;}$$

$S(t)$ is never formed. With $M = [\,G_t\,\mathrm{diag}(\sigma_a),\ \mathrm{diag}(\sigma_c)\,]$, $S = MM^\top$, and the contraction $\kappa_i = \sigma^2_{a,i}\, g_i^\top S^{-1} g_i$ is the leverage of edge $i$: the squared norm of row $i$ of $Q$ in $M^\top = QR$ (dense Householder QR, rows sorted by norm). So $\sigma^2_{a^*,i} = \sigma^2_{a,i}(1 - \kappa_i)$ with $\kappa_i \in [0, 1]$ to rounding. Forming $S$ squares $M$'s condition number: with σ_a spanning 1e-8 … 1e6 kt, two independent hard rows that differ only on low-σ edges are parallel in $S$ to working precision, and an LU of $S$ put κ outside [0, 1] on 331 edges of 1995 and 368 of 2016 in `uncprop_20261014_140949_fcf53674` (#27). The QR is dense, (live edges + soft rows) × kept rows per year: on copper 2007, the largest year (21,131 live edges, 18,480 rows), it takes ≈ 2 min on 8 cores and ≈ 7 GB on top of the loaded runs (`const_20261013_114216_1ad3239e`). $\sigma^2_{a^*} = \sigma^2_a(1-\kappa)$ resolves a posterior variance only down to ≈ $\sigma^2_a\,\varepsilon$, so a nearly determined edge reads $\sigma_{a^*} \approx 0$ to within ≈ $10^{-8}\,\sigma_a$.

Posterior std and confidence interval:

$$\sigma_{a^*,i}(t) = \sqrt{\max(\sigma^2_{a^*,i}(t), 0)}, \qquad [\text{lower}_i,\, \text{upper}_i] = \big[a^*_i(t) - z\,\sigma_{a^*,i}(t),\; a^*_i(t) + z\,\sigma_{a^*,i}(t)\big], \qquad z = \Phi^{-1}(1 - \alpha/2),$$

with `lower` clipped at the bound row's own `l` on edges that carry an ADR 0039 lower-bound row and nowhere else (block path): the `ConstraintRun`'s `l` / `u` hold the prior box and the zero pin, which reach the feasibility probe, not the QP.

##### Hard rows and the `Σ_c^full` block structure

σ_c on hard rows is forced to **exact zero** before the per-t computation (see [`condition_sigma_c(hard_mask=...)`](../src/pysuto/_conditioning.py)); soft rows receive a numerical floor only. This preserves the $\Sigma_c^{\mathrm{full}} = \mathrm{blkdiag}(\mathbf{0}_h,\, \Sigma_{c,s})$ structure the derivation relies on. Hard-balanced edges then produce **zero-width** CIs (`lower = a* = upper`) — this is the correct, expected behaviour.

##### The active set (block path, #27)

The formula holds for equality constraints; the QP also has hard **inequalities** (`nonneg` cone: the ADR 0039 lower bounds and the ratio bands). The posterior is the QP's linearisation at its active set at `a*(t)` ([ADR 0044](adr/0044-the-posterior-is-the-qps-linearisation-at-its-active-set.md)):

- a hard inequality row **binds** when `G·a* − c ≥ −bind_tol` (`1e-6` kt), read from `OptimResult.residuals`;
- a binding lower bound **pins** its edge (**bound-active**): `σ²_a → 0` in `S(t)` and `σ_a* = 0` (a zero-width interval at the bound), instead of adding a row; the mask is persisted as `bound_active`;
- a binding band enters as a hard equality; slack bounds and bands drop out;
- rows left without a live (unpinned) edge are dropped, and hard rows linearly dependent on the others over the live edges (closed balance loops, a band's two rows at `0 = 0`) are dropped after a pivoted Cholesky of the unit-diagonal Gram `G_h·G_hᵀ` (`rank_tol`; unweighted, since a σ²-weighted Gram makes rows that differ only on low-σ edges look parallel), so `S(t)` stays non-singular with every kept hard row at exactly zero σ_c.

Per year the sidecar records the `PeriodDiagnostics` fields: the traces, `max_resid_hard`, `kappa_max`, and the counts `n_bound_active`, `n_bands_binding`, `n_hard_dependent`, `n_rows_kept`, `n_scale_totals_left_out`, `n_forced_pinned` and `n_forced_free`. Its `stage_config` records the `UncPropConfig` fields: the four σ floors, `bind_tol`, `rank_tol`, `exclude_scale_totals` and the opt run's `prior_mode`.

##### Totals and ratios (#81)

The marginals do not give the σ of a total: the constraints correlate the edges, so adding the σ_a* of a node's legs in quadrature misstates the node total. The exact variance of an aggregate $w^\top a^*$ comes from the same QR. With $u = \mathrm{diag}(\sigma_a)\,w$ over the live edges, padded with zeros to $v$ over $M^\top$'s soft rows,

$$\mathrm{var}(w^\top a^*) = w^\top\Sigma_a w - (G\Sigma_a w)^\top S^{-1} (G\Sigma_a w) = \lVert u\rVert^2 - \lVert Q^\top v\rVert^2 .$$

`compute(..., aggregates=AggregateSpec(names, W))` returns the K×K prior and posterior covariance of K totals, their value at `a*` and the quadrature σ, in memory. `W` carries no valuation: each column keeps to one valuation, and its value and σ are in that valuation's unit (kt CC for `CC`); a column that mixes Mass and CC edges returns a σ in no unit, and nothing checks it. The years are separate QPs, so a total over several years sums the years' contributions, and totals of different years never covary. A ratio or index of totals gets its σ by the delta method on that covariance. `draws={year: k}` returns posterior deviations $\mathrm{diag}(\sigma_a)\,(I - QQ^\top)\,\xi$ from the caller's generator. They satisfy every kept hard row and pin exactly, so a function through the Leontief inverse gets its delta-method σ by finite differences along them. `force_pinned` / `force_free` override the slack rule edge by edge, for the degenerate bounds #99 found at `bind_tol`. [`scripts/report/table3_intervals.py`](../scripts/report/table3_intervals.py) puts Birge-scaled intervals beside Table 3 and SI S18b.

##### Sanity invariants (checked in tests)

- **Monotonicity:** $\sigma^2_{a^*,i} \leq \sigma^2_{a,i}$ for every $i$.
- **PSD-ness:** $\sigma^2_{a^*,i} \geq 0$ (clipped after the variance update).
- **Hard residual:** $\|G_h a^*\|_\infty < 10^{-6}$ — verified via the `max_resid_hard` diagnostic.
- **Byron (1978) limit:** as $\Sigma_c \to 0$, the formula collapses to the classical hard-only reduction.

#### Classes

- **`BaseUncProp`** ([uncprop.py](../src/pysuto/uncprop.py)) — ABC with a single abstract method `compute(opt_run_id, alpha) → UncPropResult`. Future concretes (`MCUncProp`, `BoundedKalmanUncProp`, `KKTSensitivityUncProp`) slot in as siblings.
- **`PosteriorSystem` / `PeriodRows`** ([posterior.py](../src/pysuto/posterior.py)) — one year at the QP's active set: `PosteriorSystem.at_active_set(PeriodRows, σ_a, σ_c, bind_tol=, rank_tol=)` reduces the year, factors the whitened QR once and serves `kappa` and `sigma_a_star`, `aggregate(W_t, F_opt)` and `draws(n, rng)` (one `rng.standard_normal((n_rows, n))` call per drawn year).
- **`KalmanUncProp`** ([uncprop.py](../src/pysuto/uncprop.py)) — closed-form GLS concrete: validates the partition and loops over the years, one `PosteriorSystem` each, on the block path. Cross-stage discovery (`opt_run_id` → `const_run_id` via the opt sidecar) happens inside `.compute()`; persistence via `.persist(result, opt_run_id, label)`.
- **`UncPropResult` / `UncPropTimestep`** ([uncprop.py](../src/pysuto/uncprop.py)) — return dataclasses. `UncPropTimestep` holds `(sigma_a_star, lower, upper, diagnostics, cols_t, bound_active, lower_bound, keep)` per t (year-local over `cols_t`, `keep` over the year's rows); `diagnostics` is a `PeriodDiagnostics` record, and `UncPropConfig` is the record of the sidecar's `stage_config` (the σ `Conditioning`, the tolerances, the ablation flag, `prior_mode`) that the diag reads; `a*` is **not** stored — readers join on the upstream `opt_run_id`.
- **`UncPropRunRegistry`** ([registry/uncprop.py](../src/pysuto/registry/uncprop.py)) — Stage-5 output registry; harmonized run-id (`uncprop_<ts>_<code>`), per-t `.npz`, diagnostics in sidecar.
- **`condition_prior` / `condition_sigma_c`** ([_conditioning.py](../src/pysuto/_conditioning.py)) — shared helpers also used by `Solver`, guaranteeing that uncprop applies the same σ_a floor / ceiling rules the solver applied. `Conditioning.prior_of(run)` is the one pairing of the run's `a_prior_global` and `sigma_a` that `Solver`, `PeriodQP`, Stage 5 and both stats diagnostics call, so none re-sources the prior from `a0`. Their default values live there only: Stage 4 records the floors it used in the opt sidecar's `stage_config`, Stage 5 applies the recorded ones (an older run falls back to the defaults with a logged warning).

#### Key parameters

| Parameter | Default | Effect |
|---|---|---|
| `alpha` (passed to `.compute()`) | `0.05` | CI level — Gaussian quantile $z = \Phi^{-1}(1-\alpha/2)$ |
| `sigma_a_floor_abs` | `1e-8` | Same as `Solver` (matched for prior consistency) |
| `sigma_a_floor_rel` | `1e-5` | Same as `Solver` |
| `sigma_a_ceiling_factor` | `1e5` | Same as `Solver` |
| `sigma_c_floor` | `1e-9` | Floor on soft-row σ_c; hard rows are forced to exact zero regardless |
| `bind_tol` | `1e-6` | kt — a hard inequality row binds at `a*` when `G·a* − c ≥ −bind_tol` (`UncpropKnobs.BIND_TOL`; `--set` or the case's `driver_knobs["uncprop"]` replaces it) |
| `rank_tol` | `1e-10` | Pivot tolerance of the scaled hard-block pivoted Cholesky that drops dependent hard rows (driver knob `RANK_TOL`) |
| `exclude_scale_totals` | `False` | Ablation (#87): leaves the scale totals and scrap level anchors (`row_meta.type == "sum"`, `variant` in `SCALE_TOTAL_VARIANTS`) out of `S(t)`; `a*` is untouched and the count lands in `n_scale_totals_left_out` (driver knob `EXCLUDE_SCALE_TOTALS`, recorded in `stage_config`) |

#### Use case

Run Stage 5 on the toy case in [tutorial/05_posterior.ipynb](../src/pysuto/tutorial/05_posterior.ipynb).

#### Diagnostics

`UncPropDiag` ([diag/uncprop.py](../src/pysuto/diag/uncprop.py)) renders the Stage-5 portfolio from the all-years edge frame of `UncPropStatsDiagnostic`. It is built live (`UncPropDiag(result, opt_results, const_run, acc=…, imp_result=…)`) or from disk (`UncPropDiag.from_uncprop_id(uncprop_run_id)`, which follows the sidecar to the opt, const and imputation runs). The driver renders it after `persist()`; `python -m pysuto uncprop-diag <uncprop_run_id> --data-dir <dir> [--regions …]` re-renders a persisted run (`--data-dir`, default `data`) into `<data-dir>/proc/uncprop/<id>/diag/`. Vocabulary is GLOSSARY.md's: **posterior contraction** `κ`, **prior class**, and the κ–z quadrants.

- **UD-R-01** — κ against the signed defect `z`, hexbin weighted by `max(|a_prior|, |a*|)` (kt), one panel per prior class × valuation, bound-active edges circled.
- **UD-R-02** — prior `a_prior ± z_α·σ_a` against the posterior `[lower, upper]` over the years, for the top-12 identities per valuation.
- **UD-R-03** — QQ plot of the **standardised shift** `z/√κ` against N(0, 1), one panel per prior class × valuation, over the edge-years that are not bound-active, have `κ ≥ 0.01` and are not flat; the N(0, R) line uses the run's **Birge ratio**.
- `contraction_summary.csv` — edge count and Σ weight per year × valuation × prior class × quadrant.
- `calibration.csv` — per valuation × prior class: the share with `|z/√κ| > 3` (N(0, 1) expects 0.27 %), unweighted and weighted by `max(|a_prior|, |a*|)`, the quantiles of `|z/√κ|`, and the same shares beyond `3·√R`.
- `birge.csv` — the Birge ratio `R = Σz²/dof` per year and over the run: `Σz²` is the QP objective at `a*` (SolverDiag's objective decomposition), `dof` = Stage 5's `n_rows_kept + n_scale_totals_left_out + n_bound_active` minus `n_bound_active_at_prior` (pins whose prior already sits on the bound, within `bind_tol`: zero by construction, no degree of freedom); it carries the half-widths `z_α` and `z_α·√R` of the raw and the Birge-scaled interval. `UncPropStatsDiagnostic.birge_interval(frame)` gives the scaled interval per edge-year; the stored `lower` / `upper` are never rescaled.
- A scale-total ablation run (`exclude_scale_totals`) gets no UD-R-03, no `calibration.csv` and no Birge interval: its `z` comes from the full fit, its `κ` and `σ_a*` from the reduced `S(t)`. Its Birge ratio is the full fit's.

Before the active set (#27) no copper chain could run Stage 5: every hard inequality row entered `S_t` as an equality and made it singular.

#### Caveats

The closed form is the **Laplace approximation** of the true posterior — acceptable for tightly-distributed flows but increasingly approximate for wide log-normal pedigree tails.

#### Glossary detail, Stage 5

The glossary entries below keep their definition and their aliases to avoid. This section holds the detail they leave out; each block names its entry.

**Posterior contraction (`κ`)** ([GLOSSARY.md](../GLOSSARY.md))

"Shrinkage" is a statistics term for the pull of an estimate toward the prior mean — our defect.

**Prior-carried / confirmed / overruled / unexplained move** ([GLOSSARY.md](../GLOSSARY.md))

- The quadrants are cut at `κ = 0.5` and `|z| = 3`.
- Prior-carried is `κ < 0.5`, `|z| ≤ 3`; confirmed is `κ ≥ 0.5`, `|z| ≤ 3`; overruled is `κ ≥ 0.5`,
  `|z| > 3`; unexplained move is `κ < 0.5`, `|z| > 3`.

**Standardised shift (`z/√κ`)** ([GLOSSARY.md](../GLOSSARY.md))

- The shift is read only on edge-years with `κ ≥ 0.01`.
- Its **tail share** is the share beyond `|z/√κ| = 3` (0.27 % under N(0, 1)).

### Stage 6 — PSUT/PIOT builder

Downstream of the solver: **materialise** the solved edge vector `a*` (`OptimResult.F_opt`) as numeric **physical supply-use tables (PSUT)** — supply `S`, use `U`, final use `Y`, plus boundary blocks `E`/`O`/`P` — per period and per valuation (`CC`, `Mass`), reusing the existing supply/use masks and the SB nodes' boundary roles. From each PSUT it builds the symmetric **physical input-output table (PIOT)**: the market-share (industry-by-industry) construct, with `Z`, `A = Z·x̂⁻¹` and `L = (I−A)⁻¹` over the region × process network (with one producer per commodity, as in copper, it coincides with the product-by-product one); the PIOLab / Suh (2004) product-by-product construct, by-products endogenised as negative inputs with `A = B·D`, is #20. It ships the classical analytics: footprints / embodied flows, embodied bilateral trade, ew-MFA headline indicators, and multipliers / SDA. v1 is point-estimate only (Stage-5 σ propagation deferred). Rationale and the deliberate *no pySUT / pymrio dependency* are recorded in [ADR 0007](adr/0007-downstream-psut-piot-follows-piolab-suh-no-external-io-lib.md).

**What exists — Slices 1–6 ([#18](https://github.com/florihu/pySUTO/issues/18), [#19](https://github.com/florihu/pySUTO/issues/19), [#24](https://github.com/florihu/pySUTO/issues/24), the supply-use Sankey of [ADR 0037 §1](adr/0037-psut-piot-two-classes-piot-is-a-construct-family.md), [#25](https://github.com/florihu/pySUTO/issues/25), [#21](https://github.com/florihu/pySUTO/issues/21) and [#22](https://github.com/florihu/pySUTO/issues/22)).** [psut.py](../src/pysuto/psut.py) ships the **tidy-canonical `PSUT`** ([ADR 0037](adr/0037-psut-piot-two-classes-piot-is-a-construct-family.md)): one row per directed edge per (period, valuation), every row classified into its **block** by the SB node's boundary role — `S` Process→Flow, `U` Flow→Process, `Y` Flow→SB·final_demand, `E` SB·nature→Process, `O` SB·secondary→Process, `P` Process→SB·secondary, and `W` Process→SB·nature (empty in copper); an edge outside that taxonomy raises — with the block matrices as pivot *views* labelled from the accounting structure's node index (which carries each SB node's `role`), identical in every period. The table carries **every** valuation; `primary` (default the content valuation, copper `CC`) is the one the views default to. The product-by-product construct (#20) is the one open member of the family; the decisions behind the order are in ADR 0037.

- **`PSUT.from_opt_run(opt_run_id, timesteps=None, *, data_dir="data", primary=None)`** — loads every timestep and every valuation of a persisted run, resolves the `AccountingStructure` through provenance (opt sidecar → `const_run_id` → const sidecar → `acc` id) and places the year-local `F_opt` on global edge ids via `cols_t`.
- **`PSUT.from_results(results, acc, primary=None)`** — in-memory handoff; `results` is the solver's `dict[timestep, OptimResult]`, typed by the `OptimResultsLike` protocol (`timestep`, `F_opt`, `cols_t`), so the PSUT never depends on `OptimResult` internals.
- **Views and selection** — `S`, `U`, `Y`, `E`, `O`, `P`, `W` (or `block(name)`), each taking `(period=None, valuation=None)` and defaulting to the latest period and the primary valuation; boundary levels are named by role (`nature`, `secondary`, `final_demand`); `realized_conc()` is the per-edge `CC/Mass` ratio joined on the edge template; `periods()`, `latest()`, `at(period)`. Time is a column of the table and is never aggregated.
- **Aggregation** — `aggregate(region=<map|'World'>, sector=<map>, keep_crossings=False)` is a pushforward on the table: the maps apply to both facets, rows are summed over every key column (`period`, `valuation`, `block` and the entity kinds never merge; a sector map may only merge one entity kind), and `keep_crossings=True` stamps `region_crossed` before the relabel so the realized traded share survives a World collapse. Chainable; the steps are recorded in the sidecar.
- **Supply-use Sankey** — `psut.sankey(period=None, valuation=None, **spec)` returns a Plotly figure: processes and commodities as nodes, the S/U rows as links, boundary blocks as their own nodes, border-crossing use / final-use flows as separate traded links; `min_val`, `split_traded`, `title`, `unit`, `layout` fill a `SankeySpec`; nodes are placed by longest-path depth so residual and input nodes sit beside their process. The plotting code lives in [diag/psut.py](../src/pysuto/diag/psut.py) (`sankey_tables` is the pure-pandas half), imported lazily — the data class never imports Plotly at module level.
- **PIOT** — `psut.to_piot('market_share', level='Z')` returns a [`PIOT`](../src/pysuto/piot.py), a derived view that is never persisted: the **process network** under the market-share construct (`D = S·q̂⁻¹`; every use row `f → q` becomes edges `p → q` carrying `f` at `D[p,f]·U[f,q]`, every final-use row `p → d` likewise, boundary rows carried as they are, `region_crossed` travelling along), with `Z()` (process × process), `D()` (the shares) and the process-network `sankey()` through the same renderer. `suh_product` raises `NotImplementedError` until #20.
- **Levels `A` and `L`, footprints, ew-MFA** — `to_piot(level='L')` unlocks the industry-by-industry calculus on that network: `x()` (`Z·1 + y`), `y()`, `A()` (`Z·x̂⁻¹`), `L()` (`(I−A)⁻¹`, so `L·y = x`, except for output delivered to a process with no useful output), `intensity(extension)` for the `E` (extraction) or `O` (secondary) inflow per unit of output, `footprint(extension, by='fd'|'region'|None)` (`e·L·ŷ`, summing to the extension's total), `embodied_trade(extension)` (extraction region × consuming region), `ew_mfa()` per region (`DE`, `imports`, `exports`, `PTB`, `DMI`, `DMC`, `RMC`), `multipliers()` (column sums of `L`) and `sda(period_a, period_b)` (two-factor polar decomposition of `Δ(L·y)`, which is `Δx` where `L·y = x`). With one producer per commodity, as in copper, these equal what the Suh construct would give.
- **Persistence** — `PsutRunRegistry` writes `data/proc/psut/<psut_run_id>/timesteps/t_<period>.parquet` + `nodes.parquet` with `parents.upstream.opt_run_id`, and records `valuations`, `primary` and the blocks in the sidecar; `python -m pysuto psut --opt-run-id <opt_run_id> [--set PRIMARY=CC] [--sankey 2020 2024] [--figs-dir figs/psut] [--no-png]` is the one-command CLI, the flag writing both Sankeys per period — `sankey_supply_use_World_<period>_<valuation>.html` and `sankey_process_network_…` — plus a PNG when kaleido can render, under `figs/psut/`. `run_psut` persists and calls `diag.psut.export_world_sankeys`; the toy's `stage6` calls `diag.psut.write_sankey` for its one PNG. The unit label of a figure comes from the view (`PSUT.valuation_units`, built from the acc's valuation roles).

Run Stage 6 on the toy case in [tutorial/06_psut_piot.ipynb](../src/pysuto/tutorial/06_psut_piot.ipynb); [tutorial/07_scoreboard.ipynb](../src/pysuto/tutorial/07_scoreboard.ipynb) scores the whole chain.

#### Glossary detail, Stage 6

The glossary entries below keep their definition and their aliases to avoid. This section holds the detail they leave out; each block names its entry.

**Traded (realized) vs tradable; `region_crossed`.** ([GLOSSARY.md](../GLOSSARY.md))

- The boolean `region_crossed` is stamped before a region collapse (`keep_crossings`) so it survives
  aggregation.
- Supply edges are always same-region; **Use** edges *and* **final-use (`Y`) edges** can be
  `region_crossed` — in copper 6,486 of 6,627 `Y` edges cross regions in 2020 (cathode into foreign
  final use), as many as the `U` edges do.

**PSUT (physical supply-use table)** ([GLOSSARY.md](../GLOSSARY.md))

- The block matrices — supply `S` (useful output), use `U`, final use `Y`, plus boundary blocks
  nature-input `E`, SEM-input `O`, SEM-output `P`, nature-output `W` — are **derived pivot views**
  of that same PSUT.
- Do not use "SUT" for a numeric realisation (long or matrix), and do not read "PSUT" as *matrices
  only*: the matrices are one view; the tidy table is the canonical other.

**Block** ([GLOSSARY.md](../GLOSSARY.md))

- For the boundary blocks, the block is read off the `SB` node's boundary role. `W` is empty in
  copper.
- The tidy table carries the block as the `block` column and each matrix view is one block's pivot.
- A loaded structure's `supply` mask also holds `P`, its `use` mask `E` and `O`.

**Aggregation (pushforward)** ([GLOSSARY.md](../GLOSSARY.md))

- `region_crossed` is stamped **before** the relabel, at the finest resolution ever seen (a two-step
  collapse keeps the country-level stamp), so the realized traded share survives a World collapse.
  `edge_id` does not survive.
- `region_crossed` read at the aggregated resolution is not the realized crossing: it is the
  root-resolution crossing.

**Supply-use Sankey** ([GLOSSARY.md](../GLOSSARY.md))

- The boundary inputs `E`/`O` sit on the left, the outputs `P`/`W`/`Y` on the right.
- A border-crossing `U`/`Y` flow is a traded link by `region_crossed`, or by distinct regions.
- In copper it carries the same numbers as the process-network Sankey — `D` is the identity (ADR
  0037 §1) — with the commodity nodes shown rather than contracted into edge labels.
- A node's total is the throughput of that (period, valuation) and of nothing else.

**Construct** ([GLOSSARY.md](../GLOSSARY.md))

- The table-shape axis follows Miller & Blair ch. 5 / Eurostat; the market-share rule is
  `D = S·q̂⁻¹`, fixed-product-sales.
- The by-product axis follows Altimiras-Martin 2014. **Suh** *alters* `A`/`L` (the PIOLab/Wieland
  choice, project primary).

**Process network** ([GLOSSARY.md](../GLOSSARY.md))

- The boundary pseudo-nodes are `Nature`, `FD`, SEM-in and SEM-out.
- Allocation does not apply to disposals-to-nature (Altimiras-Martin 2014, fn. 3).
- The process network is built by `PSUT.to_piot('market_share', level='Z')` as a tidy edge table
  (`block ∈ {Z, Y, E, O, P, W}`, `Z` = inter-process; each edge names its `commodity`;
  `region_crossed` travels with the row it came from), with `Z()` the process-by-process pivot and
  `D()` the shares.
- Do not draw the supply legs `S` as their own edges: they only attribute producers.

**ew-MFA headline indicators** ([GLOSSARY.md](../GLOSSARY.md))

`region_crossed` rows of a collapsed table count as both imports and exports.

**PIOT (physical input-output table)** ([GLOSSARY.md](../GLOSSARY.md))

The **product-by-product** PIOT (commodity×commodity) is #20.

**Technical coefficients `A`** ([GLOSSARY.md](../GLOSSARY.md))

- For the product-by-product construct `A = B·D` (#20).
- Do not confuse `A` with the lowercase **edge vector `a`** (the decision variable) — case
  distinguishes them.

### Glossary detail — framework and cross-stage

The glossary entries below keep their definition and their aliases to avoid. This section holds the detail they leave out; each block names its entry.

**Control total** ([GLOSSARY.md](../GLOSSARY.md))

**ROW (Rest-Of-World) totals are not imposed** (ROW-excluded).

**Knob** ([GLOSSARY.md](../GLOSSARY.md))

- The case's section carries the Stage 2 and 3 knobs (#120).
- The solver's stopping rule (`TOL_GAP_REL`) is a knob but is reported as *termination*, apart from
  the judgement values.

**Key result** ([GLOSSARY.md](../GLOSSARY.md))

The three tests are set out in [docs/agents/key-results.md](agents/key-results.md).

**Role** ([GLOSSARY.md](../GLOSSARY.md))

- The boundary roles are the three system-boundary categories above; a `secondary` node is an input
  when reached by a use edge and a residual output when reached by a supply edge.
- Labels are the case's, roles are the framework's; "entity kind" is not a word for a role.

**Relation** ([GLOSSARY.md](../GLOSSARY.md))

- A constraint row is emitted by `pysuto.constraints.emit`.
- A **process recipe**, a Flow-node balance and a `conc`/`eff` params row are **relation sources**
  (below), not relations: a recipe references its Process node's balance and carries the pooled
  `eff` ratio; the Mass twin is the per-edge `conc` ratio.

**Case** ([GLOSSARY.md](../GLOSSARY.md))

`--case` resolves a path, a dotted module or a bundled alias (#120, #187); the copper case is the
first, `scripts/copper.py` (ADR 0047).

**Acc spec** ([GLOSSARY.md](../GLOSSARY.md))

An `acc.json` and the copper case's four ODS/CSV files are two formats of it, each with its reader
(`read_acc_spec_json`, `read_acc_spec_ods`; [ADR
0046](adr/0046-an-accounting-structure-is-declared-by-a-spec.md)).

**Application** ([GLOSSARY.md](../GLOSSARY.md))

Copper's application is the repository's `scripts/` ([ADR
0047](adr/0047-pysuto-ships-no-study-case.md)).

---

## Module reference

> Contributors / LLM assistants: see [CLAUDE.md](../CLAUDE.md) for behavioural rules.

| File | Public API | Responsibility |
|---|---|---|
| [acc.py](../src/pysuto/acc.py) | `AccountingStructure`, `RuleSet`, `BoundaryRole`, `ValuationRole`, `read_acc_spec_ods`, `read_acc_spec_json`, `read_acc_spec_dir`, `require_compatible_acc`, `check_feed_accs` | Built from an acc spec (`AccountingStructure.from_spec`); the ODS/CSV files and `acc.json` are its two formats, read by `read_acc_spec_ods` / `read_acc_spec_json` (`read_acc_spec_dir` picks one). The roles a case binds its labels to: `acc.boundary_roles` (SB sector → `BoundaryRole`) and `acc.valuation_roles` (`.content`, `.gross`, the bound labels), which the library reads in place of labels (ADR 0034). Root node/edge index, supply–use topology, structural edge masks (`acc.masks["supply" | "use" | "tradable" | "sb" | "cross_region"]`; `cross_region` is the edge scope of bilateral feeds, ADR 0014), per-edge bounds. `require_compatible_acc` compares two acc versions' specs on the keys a consumer depends on (#53, #119). |
| [admissibility.py](../src/pysuto/admissibility.py) | `NodePairTable`, `node_pair_table`, `edge_index_from_pairs`, `structural_masks` | The admissible edge space as a vectorised node-pair table (#245): the pairs the `RuleSet`'s sector, entity and region rules admit in row-major order, the edge index built from them (time outer, valuation inner; this order defines every array index downstream) and the structural masks, one function for the build and the load of a structure. Imports nothing from `pysuto`. |
| [acc_store.py](../src/pysuto/acc_store.py) | `save`, `load`, `write_build_record`, `check_built_acc` | The persisted form of an `AccountingStructure` under `<storage_dir>/<id>/` (#243): the index tables, `bounds_l.npy` / `bounds_u.npy`, `masks_user.npz` and a JSON header `metadata.json` (axes, node ids, roles, rule tables); `load` also reads the pickled `metadata.pkl` of a directory saved before #243 and never opens its `edge_index_all.csv`, `A.npz` or `A_nodes.npz`. The build record beside it names the acc input version it came from; `check_built_acc` checks it against a run's acc ref. |
| [conc.py](../src/pysuto/conc.py) | `ConcordanceTable`, `WeightMatrix` | src→root edge mapping (`from_raw`: maps, user weights, `apply_fan_policy`); sparse CSR `W`. |
| [feed.py](../src/pysuto/feed.py) | `DataFeed` | Owns `weight_matrix`, pedigree, `F_src`. |
| [feedpipe.py](../src/pysuto/feedpipe.py) | `FeedSpec`, `WeightsContext`, `PropagatedContext`, `run_feed`, `log_concordance_start`, `log_concordance_summary`, `check_file`, `step_A_read_metadata`, `step_C_build_weight_matrix`, `step_D_apply_and_propagate`, `build_F_src`, `propagate_with_row_penalty`, `register_feed` | Stage 1 orchestration. |
| [unc.py](../src/pysuto/unc.py) | `PedigreeScores`, `UncertaintyMixin`, `PropagationResult` | Pedigree→CV (Laner et al.); Lp / power-mean propagation through `W`. |
| [meta.py](../src/pysuto/meta.py) | `DataFeedMetadata` | Parses the Excel sidecar. |
| [registry/](../src/pysuto/registry/) | `BaseOutputRegistry`, `DataFeedRegistry`, `ImputationRunRegistry`, `ConstraintRunRegistry`, `OptimRunRegistry`, `UncPropRunRegistry`, `PsutRunRegistry`, `SweepRunRegistry`, `RegistryEntry`, `make_run_id`, `build_sidecar`, `stage_timer`, `stage_lock`, `stage_locked`, `LockHeld` | Harmonized output registries (Stages 1–6); shared run-id pattern + sidecar schema; `BaseOutputRegistry.adopt` registers a sidecar-only run (the tests that need a parent run without its result; #262); the advisory stage lock on `data/proc` (#101), which every `stages.run_*` and the toy's `ToyRun.stage1`/`stage4`–`stage6` hold for their call through the `stage_locked` decorator (#261): the lock is re-entrant for the thread that holds it, so a chain in one process nests. **Subpackage layout:** `base.py`, `feed.py`, `imputation.py`, `constraint.py`, `optim.py`, `uncprop.py`, `psut.py`, `sweep.py`, `lock.py`, `_sidecar.py`. |
| [input_registry.py](../src/pysuto/input_registry.py) | `InputRegistry`, `InputRegistries`, `pins_from_inputs`, `input_pins` | Per-kind versioned snapshot store for `feed`, `acc`, `params`, `mask` inputs; hardlink dedup; auto-bump on content-hash change; pins that replay a sidecar's input versions (#53). Imports nothing from `acc`; the spec-comparing checks of acc versions live in `acc.py` (#119). |
| [knobs.py](../src/pysuto/knobs.py) | `KnobSet`, `OptKnobs`, `UncpropKnobs`, `PsutKnobs`, `STAGE_KNOB_SETS`, `parse_overrides`, `add_knob_args`, `overrides_from_cli`, `write_run_id` | The knobs of every stage as one `KnobSet` each (`knobs`, `recorded`, `with_knobs`; the Stage 4–6 defaults are its `# USER CONFIGURATION` block) and the `--set KNOB=VALUE` / `--run-id-file` protocol. Every stage has one `KnobSet`, and `CaseSpec.knobs_for(stage, overrides)` applies the defaults, the case's `driver_knobs` and the overrides in that order, each checked against the type of the default; ADR 0045's boundary stands (a knob is overridden at the command, as a type-checked literal). |
| [case.py](../src/pysuto/case.py) | `CaseSpec`, `Section`, `ImpSection`, `ConstSection`, `FillEntry`, `CascadeStep`, `Cascade`, `CaseContext`, `resolve_case`, `ALIASES`, `add_case_arg`, `case_from_args` | A case as a typed declaration (#120), the `--case` resolver (#187) and the drivers' `--case` option (`add_case_arg` / `case_from_args`, which end a driver through `parser.error`): its acc id, one frozen section per stage and the `driver_knobs` it sets on the Stage 4–6 drivers (#124), whose UPPER_CASE fields are the stage's knobs and whose entries and functions (the Stage 2 `cascade` of `FillEntry` data and `terminal`, the Stage 3 `builders`, selectors) build over a `CaseContext`; `with_knobs` applies `--set`, `knobs_for(stage, overrides)` resolves a stage's knobs (the section for Stages 2 and 3; for Stages 4–6 the defaults of its knob set, `driver_knobs`, then the overrides), `describe` serialises a section into a run's `stage_config["case"]`, `recorded` derives the knob values a Stage 2 or 3 sidecar records in `stage_config` (every knob under its lower-case name; `RECORDS` renames, and a name that is no knob raises; the optional `extra_config(ctx)` hook adds the values that are no knob) (#258). |
| [scripts/copper.py](../scripts/copper.py) | `copper.CASE`, `CopperImp`, `CopperConst`, `CASCADE`, `terminal`, `builders`, `pre_impute`, `post_impute`, `nodata_anchor_exempt`, `stage1`, `scale_total_resolver` (over `constraints.anchors`, #145) | The copper case, which lives in the repository and not in the package (ADR 0047): a module beside the drivers, outside the import direction, that imports the library. It holds the copper Stage 2 and 3 model: every knob at its shipped value, the declared imputer cascade, the constraint builders, which call the σ algorithms of `pysuto.impute` (#121, #144); the Stage 2–6 drivers take `--case <reference>` (the `scripts/` drivers default to `scripts/copper.py`, resolved by path; `copper` imports `copper_labels` one way) and `python -m pysuto run` requires it; `pysuto.case.resolve_case` resolves a bundled alias, a dotted module or a file path to the module's `CASE` and stamps it with `case_source` (`alias:<name>`, `module:<dotted>` or `path:<abs>`) and `case_sha256` (the sha256 of that module's source file), which a run records in `stage_config["case"]` and which stay out of `CaseSpec` equality; `with_knobs` keeps them, while a case built in Python, or changed structurally with `dataclasses.replace` on a module's own `CASE`, carries neither (clear both on a resolved case before changing it; #187); the drivers parse arguments, take the stage lock and run the stage. |
| [stages.py](../src/pysuto/stages.py) | `run_feed`, `run_imp`, `run_const`, `run_opt`, `run_uncprop`, `run_psut` | The bodies of the stages as library functions over a `CaseSpec`, a data dir and the upstream run id (#124, #186); the toy's `ToyRun.stage2` / `ToyRun.stage3` call the first two, and `python -m pysuto run` all five. Each takes its knobs from `CaseSpec.knobs_for` (the Stage 4–6 defaults sit in `pysuto.knobs`). `pysuto.case.check_case` refuses a run made by another case. |
| [compare.py](../src/pysuto/compare.py) | `compare_chains`, `lineage`, `first_difference`, `format_report`, `CompareError` | `python -m pysuto compare` (#157): two chains by their leaf run ids, paired stage by stage and compared array by array; imports nothing from `pysuto`, writes nothing. |
| [pipeline.py](../src/pysuto/pipeline.py), [\_\_main\_\_.py](../src/pysuto/__main__.py) | `Pipeline`, `Chain`, `StepFailed`, `Axis`, `Sweep`, `STEPS`, `ALL_STEPS`, `TIED`, `STEP_GB`, `split_key` | The stages composed as steps, each in a child process, Stage 1 (a case's hook) to Stage 6 (`python -m pysuto run`, #125); one chain per `run(overrides, label)` with `<stage>.<KNOB>` overrides (#103); random (Latin hypercube) or grid sweeps of chains, resumable, recorded via `SweepRunRegistry` (#105); a sweep may keep only its last step's runs, the others passing through a scratch store (#108). |
| [layout.py](../src/pysuto/layout.py) | `DataLayout` | The tree under a `data_dir` (`proc/<stage>/`, `input/`, `logs/`), joined in one place: the stages, `steps` and `PSUT.from_opt_run(opt_run_id, data_dir=…)` read it. A leaf: imports nothing from `pysuto`. |
| [steps.py](../src/pysuto/steps.py) | `Step`, `STEP_TABLE`, `ALL_STEPS`, `step`, `Flag` | The stage graph written once (#244): one `Step` per stage (its upstream, knob protocol, run directories and flags). `python -m pysuto <step>`, the `Pipeline` children and the stages' paths all read it. |
| [commands.py](../src/pysuto/commands.py) | `COMMANDS`, `Command`, `build_acc`, `build_edge_summary` | The subcommands that are not stages: `acc` (build the accounting structure), `solver-stats`, `solve-diag`, `uncprop-diag` (diagnostic re-renders). |
| [logging.py](../src/pysuto/logging.py) | `get_logger`, `configure_file_logs`, `start_run_log`, `add_run_handler`, `utf8_stdio_env` | Named loggers; a driver turns on one file per module under `<data-dir>/logs/` plus one timestamped file per run, all UTF-8; `start_run_log` makes stdout and stderr UTF-8, `utf8_stdio_env` does it for a child process (#293). |
| [config.py](../src/pysuto/config.py) | `load_config`, `Config`, `PipelineConfig` | Typed loader for `config/config.yaml` (`pipeline.acc_id` only). |
| [lp.py](../src/pysuto/lp.py) | `lp_combine` | The Lp / power-mean σ combiner `(Σ \|x_i\|^p)^(1/p)`, one source of truth for Stages 1–3. |
| [masks.py](../src/pysuto/masks.py) | `MaskRuleSet`, `coerce_mask`, `load_masks_csv`, `match_selector`, `WILDCARD_VALUES`, `is_wildcard` | Named boolean edge masks over an `AccountingStructure` (flat-prior CV ranges, builder scope, feed `edge_scope_mask`). It also holds the **one wildcard set** of every selector cell (masks, the bounds of an acc spec, the params tables and the sum-constraint CSV): `*`, the empty string, `nan` and `none`, stripped and case-folded, and a `None` or NaN cell; `same` is the one extension, valid in params tables only. A reader of a selector table keeps `NA` as a label (`keep_default_na=False, na_values=[""]`), so Namibia is never a wildcard. |
| [relation/params.py](../src/pysuto/relation/params.py) | `ParamRow`, `read_params`, `is_wildcard` (from `masks`), `A_FIELDS`, `B_FIELDS` | The one reader of the params CSVs (#128): `read_params(path, accepts)` parses with a single policy (sniffed delimiter, `dtype=str`, `#` comments) into frozen, typed `ParamRow`s (`agg` as a bool, `sigma()` from `unc_type`, `specificity`); each consumer declares an `ACCEPTS` set of `param_type`s, other rows are filtered and counted in the log, a malformed accepted row raises, and a soft row with no σ rule raises. `constraints/sum.py` reads another schema and stays. |
| [relation/edge_catalog.py](../src/pysuto/relation/edge_catalog.py) | `EdgeCatalog`, `EdgeKey`, `EdgeSeries`, `edge_catalog`, `expand_edge_index` | The typed edge catalog of an accounting structure (#250): `edge_catalog(acc)` decodes the edge index once and keeps the catalog on the acc object, so its lifetime is the acc's. It names an edge (`EdgeKey`, `key_of`, `edge_id`), serves the selector masks of the resolver and groups edges into series over time (`series` by `(from_id, to_id, valuation)` or any columns, `group`, `series_any`): `TimeImputer`, `ShareImputer`, `agg_buckets` and the engine's clip warning read the same grouping. |
| [relation/param_relation.py](../src/pysuto/relation/param_relation.py) | `ParamRelationResolver`, `ResolvedRelation`, `expand_edge_index`, `conc_twin_map`, `conc_nominal_lookup` | The A→B relation resolver (`expand_edge_index` is defined in `edge_catalog.py` and still imported from here by the application) over a `ParamRow` (selectors, `*` / `same` wildcards), shared by Stage 2 (`ParamSource.from_params`) and Stage 3 (`RatioConstraintBuilder` / `RatioBoundBuilder.from_csv`). |
| [relation/sources.py](../src/pysuto/relation/sources.py) | `trade_scope` | `trade_scope(acc)`: the cross-region `Flow→Process` edges of the content valuation, the trade seed's territory and the complement of the NetworkImputer's same-region one (ADR 0010); the case passes it to its imputers. |
| [relation/structure.py](../src/pysuto/relation/structure.py) | `ProcessRecipe`, `NodeBalance`, `process_recipes`, `node_balances` | The structural relation sources, derived once from the acc and cached per acc: a recipe (inputs, Flow `products`, secondary-SB `wastes` per process-region-year) and the content balance of every Flow and Process node-period. `acc` imports nothing from `impute`; the NetworkImputer reads these and raises on a recipe with more than one Flow product until co-products land (#129, #130). |
| [flow_node_balance.py](../src/pysuto/flow_node_balance.py) | `flow_node_balance`, `contradicted_flow_nodes`, `K_CLOSE` | Detects a contradicted flow node — inflow and outflow priors that disagree — for the Stage 2 and Stage 3 drivers; detection only, the policy is the caller's ([ADR 0019](adr/0019-contradicted-flow-nodes-lose-anchor-authority.md)). |
| [collector.py](../src/pysuto/collector.py) | `FeedCollector`, `FeedRegistry` | Select feeds, align onto common edge index, produce `AggregationResult`. |
| [agg.py](../src/pysuto/agg.py) | `AggregationMath`, `AggregationResult` | Build `Ω`, compute `f_agg`, `σ_agg`, coverage. |
| [impute/](../src/pysuto/impute/) | `ImputationEngine`, `BaseImputer`, `PriorLedger`, `FillImputer`, `NetworkImputer`, `TimeImputer`, `ShareImputer`, `StockChangeLeg`, `FlatPriorImputer`, `ImputationLog`, `ImputationMetadata`, `time_interp_scope`, `ScreenContext`, `damp_leg_sigma`, `screen_outlier_trade_legs`, `screen_contradicted_nodes` | Ordered imputation pipeline; per-edge provenance logging. **Subpackage layout:** `engine.py`, `base.py`, `ledger.py`, `fill.py`, `network.py`, `network_sigma.py` (the network's σ rules), `time.py`, `share.py`, `flat_prior.py`. |
| [constraints/](../src/pysuto/constraints/) | `ConstraintEngine`, `BaseConstraintBuilder`, `MassBalanceBuilder`, `SumConstraintBuilder`, `RatioConstraintBuilder`, `RatioBoundBuilder`, `FlowBoundsBuilder`, `ConstraintBlock`, `ConstraintRun`, `anchors`, `naming.ROW_META_COLS`, `naming.build_constraint_id` | Plugin constraint pipeline; persists to `data/proc/const/` via `ConstraintRunRegistry` (lives in [registry/](../src/pysuto/registry/)). **Subpackage layout:** `engine.py`, `base.py`, `mass_balance.py`, `sum.py`, `ratio.py`, `flow_bound.py`, `run.py`, `activation.py`, `bounds.py`, `partition.py`, `validate.py`. |
| [period.py](../src/pysuto/period.py) | `PeriodQP`, `PeriodProblem`, `PeriodSolution`, `row_layout`, `free_rows` | One period's rows, conditioned σ, QP, feasibility probe, objective score and read-back, built once per period (#254); imports no solver. |
| [optrun.py](../src/pysuto/optrun.py) | `OptRun`, `OptSolution`, `load_opt_run` | One opt run for the diagnostics: the year-local periods, the solution assembled from them, the const parent and the recorded σ conditioning, resolved once (#269); no pre-block path. |
| [solver.py](../src/pysuto/solver.py) | `Solver`, `OptimResult` | Stage-4 orchestrator: builds one `PeriodQP` per period (warm or cold prior) and hands its QP to an injected QP backend; imports no numerical solver. `Solver.objective_at` scores any year-local posterior under a const run's QP, split by family (#102). |
| [qp.py](../src/pysuto/qp.py) | `QPProblem`, `QPResult`, `QPBackend` | The neutral standard-form period QP and the backend protocol (ADR 0042). |
| [clarabel_backend.py](../src/pysuto/clarabel_backend.py) | `ClarabelBackend`, `ITER_DTYPE` | The production QP backend; the only module that imports `clarabel`. |
| [uncprop.py](../src/pysuto/uncprop.py) | `BaseUncProp`, `KalmanUncProp`, `UncPropResult`, `UncPropTimestep`, `PeriodDiagnostics`, `UncPropConfig` | Stage-5 posterior uncertainty: validates the partition, loops over the years (one `PosteriorSystem` each) and persists to `data/proc/uncprop/` via `UncPropRunRegistry`. |
| [posterior.py](../src/pysuto/posterior.py) | `PosteriorSystem`, `PeriodRows`, `AggregateTerms`, `lower_bound_mask`, `lower_bound_values` | One year's posterior at the QP's active set (ADR 0044): reduction, one QR of the whitened system, `κ`, aggregates and draws. |
| [tidyview.py](../src/pysuto/tidyview.py) | `TidyView`, `Provenance` | The base of `PSUT` and `PIOT`: a tidy table with period and valuation columns, one frozen `Provenance` record (`acc_id`, `acc_ref`, `opt_run_id`, `const_run_id`, `aggregation`) copied by reference into every derived view, `periods`, `resolve`, `unit_of`, `sankey` (thin delegate to `diag.psut`) and the repr; a leaf, imports nothing from `pysuto` at module level. |
| [blocks.py](../src/pysuto/blocks.py) | `BLOCK_AXES`, `BLOCKS`, `Axis`, `classify_blocks`, `axis_labels`, `pivot` | The block taxonomy of the tidy edge table: one table gives each block its row and column `Axis` (entity kind, boundary role, level name); `classify_blocks` and `axis_labels` read it, and `pivot` is the one sum-and-reindex that the PSUT blocks and the PIOT's `Z`, `D` and `y` call. |
| [psut.py](../src/pysuto/psut.py) | `PSUT`, `OptimResultsLike` | Stage-6 tidy-canonical PSUT: `from_opt_run(opt_run_id, data_dir=…)` / `from_results`, block views `S`/`U`/`Y`/`E`/`O`/`P`/`W`, `realized_conc`, `aggregate` (region/sector pushforward with `region_crossed`), `to_piot`, period selection (`at`; `periods`, `latest`, `resolve` and `sankey` come from `TidyView`); every valuation in one table with a `primary`; persists to `data/proc/psut/` via `PsutRunRegistry`. |
| [piot.py](../src/pysuto/piot.py) | `PIOT`, `market_share_network`, `market_shares`, `CONSTRUCTS`, `LEVELS` | Stage-6 PIOT as a construct family: the market-share process network (`Z()`, `D()`, process-network `sankey()`), levels `A`/`L` (`x`, `y`, `A`, `L`), `intensity`, `footprint`, `embodied_trade`, `ew_mfa`, `multipliers`, `sda`; `suh_product` is a stub until #20. A derived view of a PSUT, never persisted. |
| [_conditioning.py](../src/pysuto/_conditioning.py) | `Conditioning`, `condition_prior`, `condition_sigma_c` | Shared σ_a / σ_c conditioning rules; `Conditioning` is the four recorded floors that the solver, `objective_at` and the solver diag apply — `Conditioning.prior_of(run)` gives uncprop and the diagnostics the same effective prior the solver had. |
| [_sigma_lift.py](../src/pysuto/_sigma_lift.py) | `SigmaLift` | The Stage 3 Lp lift of σ_a and of the soft rows' σ_c (cv floor, absolute floor, `p`); the engine builds one per side from its kwargs. |
| [diag/](../src/pysuto/diag/) | `FeedDiagnostics`, `AggDiagnostic`, `ImpDiagnostic`, `ConstDiagnostic`, `SolverDiag`, `UncPropDiag`, `SweepDiag`, `sankey_figure`, `sankey_tables`, `SankeySpec`, `psut.write_sankey`, `psut.export_world_sankeys`, `TruthDiag`, `truth.prior_z`; `stats/`: `CoverageDiagnostic`, `StatsDiagnostic`, `ConstStatsDiagnostic`, `SolverStatsDiagnostic`, `UncPropStatsDiagnostic`, `SweepStatsDiagnostic` | Cross-stage diagnostic plot suites (figures), row-level stats tables (CSVs), the Stage-6 supply-use Sankey (Plotly, lazy) and, for a synthetic case, every stage's estimate scored against its ground truth (`truth.py`: error by stage, calibration and coverage, defect rank). **Subpackage layout:** `feed.py`, `agg.py`, `imp.py`, `const.py`, `solver.py`, `uncprop.py`, `sweep.py`, `psut.py`, `truth.py`, `_plot.py`, `stats/{_core,coverage,val,const,solver,objective,uncprop,sweep}.py`. |
| [tutorial/](../src/pysuto/tutorial/) | `toy`, `toy_world`, `toy_score`, `toy_ext`, `toy_coproduct`: `CASE`, `ToyRun`, `ToyImp`, `ToyConst`, `ACC_SPEC`, `ACC_REF`, `build_acc`, `truth`, `world_totals`, `make_feeds`, `SyntheticFeed`, `reveal`, `write_params`, `write_inputs`, `run_stage1`, `register_synthetic_feed`, `run_tree`, `load_acc`, `is_coproduct`, `edge_id`, `planted_edge_id`, `truth_vector`, `ACC_ID`, `SEED`, `CONTENT`, `UNITS`, `FEED_IDS`, `ENTITY`, `ALPHA`, `latest_run_id`, `upstream_run_id`, `soft_residuals`, `scoreboard`, `check_<chapter>_<n>`, `solution` | The tutorial: the eleven notebooks, the params template (`params_template.csv`) and the toy cases, at the top of the import stack beside the stage drivers; `python -m pysuto tutorial DEST` copies the notebooks and the template out (#188, #197). The toy is split in three by what a case of your own copies (#259). `toy.py` is the **case declaration and its runner**: `CASE` (knobs, cascade, terminal imputers, builders; the drivers run it with `--case toy --data-dir <dir>`, #124) and `ToyRun(root, case, label)`, one chain in a data dir with `stage1` … `stage6`, `latest` and `variant(label, case)` for an experiment's runs of the same dir under its own registry label, with no module global swapped. `toy_world.py` is the **generator**, tutorial-only: the acc spec, the planted ground truth, the three synthetic feeds, the planted defect, the params CSVs and Stage 1. `toy_score.py` scores a `ToyRun` against the truth and holds the exercise hooks (#60). `toy_ext.py` builds the notebooks' experiments and seams on `ToyRun`; `toy_coproduct.py` is the toy with a second smelter product. The toy declares its own labels, bound to roles (ADR 0034, #123), and registers copper's non-negativity rows and no other hard band (#204). |

The feed-side algorithms of a case (the BACI-trade-share weights of ICSG's producer fan, the re-export netting and the ore-grade triangle; ADR 0002, 0015, 0023, 0024, 0027) are copper application code, not library: they live in `scripts/feedprep/` (ADR 0047, #302), and `scripts/build_{trade_shares,baci_reexport,ore_grade}.py` call them. The builders and `icsg_clean.py` share one run context, `BuilderRun` (`scripts/feedprep/run_context.py`, #248): it holds the `--data-dir` paths, the registry views, the stage lock and the `parents.json` write, so no builder holds a module-global path.


### Files inside the packages

The table above names the packages; these are the files that carry its rows' parts (moved from the former file tree).

- Top level: `_provenance.py` (`now_iso`, `short_code`, `sha256_file`; timestamps, run-id codes and hashes, #279, #262) and `steps.py` (the step table every command reads).
- `relation/`: `params.py` (`ParamRow`, `read_params`), `edge_catalog.py` (`EdgeCatalog`), `param_relation.py` (`ParamRelationResolver`), `structure.py` (`ProcessRecipe`, `node_balances`), `sources.py` (`ParamSource`, `Fill`), `relation.py` and `ratio_relation.py` (`Relation`, the ratio resolver), `balance.py` and `prior.py` (the node balances, the prior relation).
- `constraints/`: `engine.py`, `base.py`, `mass_balance.py`, `sum.py`, `ratio.py`, `flow_bound.py`, `anchors.py` (scale totals and the no-data σ anchor), `bounds.py` (prior box and pin), `partition.py` (per-year blocks of `G`), `validate.py` (the raising validator and the logging report), `emit.py` (`Relation` → `G` rows), `activation.py` (the rows of one year: `rows_at`, `RatioSigma`, `SumPrior`), `naming.py` (constraint ids and row-meta names), `run.py` (`ConstraintBlock`, `ConstraintRun`).
- `diag/`: `feed.py`, `agg.py`, `imp.py`, `relaxed_close.py` (the relaxed-close exposure, Stage 2), `const.py`, `solver.py`, `uncprop.py`, `psut.py`, `truth.py` (`TruthDiag`), `sweep.py` (`SweepDiag`), `_plot.py`.
- `diag/stats/`: `_core.py` (`StatsDiagnostic`), `coverage.py`, `val.py`, `const.py`, `solver.py`, `objective.py` (objective share and decomposition, identity ranking; stateless builders), `problem.py` (`ProblemStatsDiagnostic`, the problem panel), `sweep.py`, `uncprop.py`.

### Public API

The **public surface** is what a second case imports: the names in the *Public API* column of the table above (listed per module, `file.name` for a file inside a package row). A case is a module beside the drivers (`scripts/copper.py`, `scripts/copper_feed.py`), `pysuto.tutorial.toy*` or the case a reader builds in chapter 10 of the tutorial; the library never imports one (§5). Packages declare it with `__all__`: `constraints/`, `impute/`, `registry/`, `diag/` and `diag/stats/` the names they re-export, `relation/` and `tutorial/` their submodules. A module without `__all__` is read by its row; anything absent from the table, and every name with a leading underscore, is internal and may change without notice. `tests/test_public_surface.py` imports every name that the copper case, the toy and the notebooks use from `pysuto` and refuses one that the table does not name.

The one private module a case reaches for is `pysuto._conditioning` (`condition_prior`, `condition_sigma_c`): the toy and chapters 4 and 5 of the tutorial rebuild the solver's conditioned QP to show it, and Stage 4, Stage 5 and the diagnostics import the same functions so that all of them see one prior. It stays private because a case never needs it to run: it declares its σ rules in its sections, and the floors a run used are in the opt sidecar's `stage_config`; a rename would add a public name that a second case has no use for, and the four import sites of the tutorial are the only ones outside the pipeline.

---

## Import direction

**Import direction is strictly one-way.** The table below is the layer table: a *unit* is a top-level module or subpackage of `pysuto` (edges inside a unit are free), and a row lists the units it imports at module level, then those it imports only under `if TYPE_CHECKING:`. `tests/test_import_direction.py` reads this table and walks `src/pysuto` with `ast`, so a module-level import that is not in its row fails the suite; change the code or the row, never one without the other (#217).

| unit | module-level imports | typing only |
| --- | --- | --- |
| `acc` | `admissibility`, `input_registry`, `logging`, `masks` |  |
| `admissibility` |  | `acc` |
| `acc_store` | `acc`, `logging` |  |
| `agg` | `logging`, `lp` |  |
| `blocks` | `acc` |  |
| `case` | `_provenance`, `constraints`, `impute`, `knobs`, `relation` | `acc`, `agg`, `input_registry` |
| `clarabel_backend` | `logging`, `qp` |  |
| `collector` | `agg`, `logging`, `lp` |  |
| `compare` | `layout`, `steps` |  |
| `conc` | `acc`, `feed` |  |
| `config` |  |  |
| `constraints` | `_sigma_lift`, `acc`, `flow_node_balance`, `logging`, `lp`, `registry`, `relation` |  |
| `diag` | `_conditioning`, `acc`, `acc_store`, `clarabel_backend`, `constraints`, `logging`, `optrun`, `period`, `posterior`, `registry`, `relation`, `solver`, `uncprop` | `psut`, `tidyview` |
| `feed` | `unc` |  |
| `feedpipe` | `acc`, `acc_store`, `conc`, `input_registry`, `logging`, `lp`, `meta`, `registry`, `unc` |  |
| `flow_node_balance` | `relation` |  |
| `impute` | `acc`, `agg`, `flow_node_balance`, `logging`, `lp`, `relation` |  |
| `input_registry` | `_provenance`, `logging`, `meta` |  |
| `knobs` |  |  |
| `layout` |  |  |
| `logging` |  |  |
| `lp` |  |  |
| `masks` | `logging` |  |
| `meta` | `unc` |  |
| `optrun` | `_conditioning`, `registry` | `constraints`, `solver` |
| `period` | `_conditioning`, `constraints`, `qp` |  |
| `piot` | `blocks`, `psut`, `tidyview` |  |
| `pipeline` | `_provenance`, `case`, `layout`, `logging`, `registry`, `steps` |  |
| `posterior` | `constraints` |  |
| `psut` | `acc`, `acc_store`, `blocks`, `input_registry`, `layout`, `logging`, `registry`, `tidyview` |  |
| `qp` |  |  |
| `registry` | `_provenance`, `logging`, `meta` | `constraints`, `psut`, `solver`, `uncprop` |
| `relation` | `acc`, `logging`, `masks`, `unc` |  |
| `solver` | `_conditioning`, `acc`, `acc_store`, `constraints`, `input_registry`, `logging`, `period`, `qp`, `registry` |  |
| `stages` | `acc`, `acc_store`, `case`, `clarabel_backend`, `collector`, `constraints`, `diag`, `impute`, `input_registry`, `knobs`, `layout`, `logging`, `optrun`, `psut`, `registry`, `solver`, `steps`, `uncprop` |  |
| `steps` | `case`, `config`, `knobs`, `layout`, `logging`, `registry` |  |
| `commands` | `acc`, `acc_store`, `diag`, `input_registry`, `layout`, `logging`, `registry`, `steps` |  |
| `tidyview` |  |  |
| `tutorial` | `*` |  |
| `unc` | `lp` |  |
| `uncprop` | `_conditioning`, `constraints`, `logging`, `posterior`, `registry` |  |
| `__main__` | `case`, `commands`, `compare`, `layout`, `logging`, `pipeline`, `steps`, `tutorial` |  |
| `_conditioning` | `logging` |  |
| `_sigma_lift` | `logging`, `lp` |  |
| `_provenance` |  |  |

How to read it:

- The spine runs `acc → relation → impute → constraints → solver → uncprop` with `collector → agg → impute` beside it; `input_registry`, `masks`, `unc`, `lp`, `qp`, `_conditioning`, `_sigma_lift`, `_provenance` (timestamps, short codes and sha256, #279) and `logging` lie below. `meta → unc`, `registry → meta`, `input_registry → meta`; `conc → feed → unc`; `flow_node_balance → relation`; `blocks → acc`; `psut → acc, blocks, registry` and `piot → blocks, psut` (Stage 6, a derived view). `acc_store → acc` holds the persisted form of a structure (#243: save, load, the build record); `solver`, `stages`, `psut`, `feedpipe` and the diag load a structure through it. `relation` holds the params reader `read_params` and the A→B resolver and imports `acc`, `unc` and `logging`; `acc` imports neither `relation` nor `registry`.
- `case` (`CaseSpec`) imports `_provenance`, `constraints`, `impute`, `knobs` and `relation` at module level and `acc`, `agg` and `input_registry` for typing only; `resolve_case` reaches a bundled case only through `importlib.import_module` on a name → module string, at call time, the one sanctioned reference from the library to `pysuto.tutorial` (`tests/test_case_resolution.py`). `knobs` is the `--set` / `--run-id-file` protocol of the drivers; `stages` holds the Stage 2–6 bodies over a `CaseSpec` and `pipeline` runs each step as a child process of its own subcommand (`python -m pysuto <step>`, from the Step table of `steps`); neither imports the tutorial or `scripts/`.
- `diag` is a consumer: the data layer does not import it at module level. Four call sites do so inside a function, behind a `diag_plot` flag or on use (`constraints/engine.py`, `feedpipe.py` twice, and `psut.py`'s `sankey`), each carrying a `lazy` comment. This is the current state, not a decision: whether plotting moves to the drivers is open for the Stage 1 and Stage 3 architecture sessions (#174, #177).
- The run registries sit below the stages whose result classes they rebuild, so each `load` imports its result class (`ConstraintRun`, `OptimResult`, `UncPropResult`, `PSUT`, `AggregationResult` and `ImputationLog`) inside the function and the annotations use `TYPE_CHECKING`: a deliberate back-edge family, `registry → constraints, solver, uncprop, psut, agg, impute`, kept lazy so that importing a registry pulls in no stage.
- Every other function-local import of `pysuto` names its reason in a comment (`cycle`, `lazy` or `optional`); the test requires it. `masks → relation.param_relation` is a cycle (`relation → acc → masks`), `psut → piot` is one (`piot → psut`), and `steps → stages` is one (`stages → steps` for `DataLayout`), which keeps `pipeline` and `compare` from importing the solver.
- `tutorial` is the top: it imports the library like a stage driver, and nothing but `__main__` imports it. `scripts/copper.py` is the copper case outside the package (ADR 0047): it imports the library, and the other `scripts/` import it. `__init__.py` defines `__version__` (read from the installed distribution) and imports nothing else.

---

## References

Laner, D., Rechberger, H., & Astrup, T. (2016). A novel approach to characterize data uncertainty in material flow analysis and its application to plastics flows in Austria. *Journal of Industrial Ecology*, 20(5), 1050–1063.

Lenzen, M., Wood, R., & Wiedmann, T. (2009). Matrix balancing under conflicting information. *Economic Systems Research*, 22(1), 1–23.

Pauliuk, S., Heeren, N., Berrill, P., Fishman, T., Nistad, A., Tu, Q., Wolfram, P., & Hertwich, E. G. (2019). Global scenarios of resource and emission savings from material efficiency in residential buildings and cars. *Nature Communications*, 12, 5097. *(cited for the data-category 3/4 intensive property typology used in the params relation source)*
