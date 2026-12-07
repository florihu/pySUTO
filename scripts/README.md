# scripts: the copper application

This folder holds the copper application of pySUTO: the case, the feed builders and the reports. The library in `src/pysuto/` knows nothing about copper (ADR 0047). Run every script from the repository root.

The pipeline, the run ids and the knobs are in [docs/workflow.md](../docs/workflow.md). The stages are in [docs/architecture.md](../docs/architecture.md). The copper chain runs only in a checkout that holds the licensed source data.

## The case

| File | What it is |
|---|---|
| [copper.py](copper.py) | The copper case: `CASE`, the Stage 2 and Stage 3 model as one `CaseSpec`. Pass it as `--case scripts/copper.py`. The Stage 2 and 3 knobs are fields of its sections, and the sidecars record every one of them; the class attribute `RECORDS` renames a key and `imp_extra_config` and `const_extra_config` add the values that are no knob. |
| [GLOSSARY.md](GLOSSARY.md) | The application's glossary: the terms that only copper's sources, feeds, labels, regions and products use, in the format of the [method's glossary](../GLOSSARY.md). |
| [copper_labels.py](copper_labels.py) | The case's labels: `LABELS`, the one `TradeLabels` record that the trade-share and re-export algorithms of `feedprep` read, `ORE_GRADE_LABELS`, and the ids and scalars the builders and feed specs share. It imports no pandas and no other case module. |
| [copper_inputs.py](copper_inputs.py) | What the two trade builders read from the registered inputs: the eff nominals, the raw-ICSG readers (usage, intake, production) and the parents of the trade-share weights. |
| [copper_feed.py](copper_feed.py) | Stage 1 of the case, the feed side: the three `FeedSpec`s, the loaders and the observed zeros of the ICSG feed. |
| [copper_stage1.py](copper_stage1.py) | The Stage 1 build order as the table `STEPS`, with its guards, the hook `run_stage1` and `drive`, the body of the feed drivers. |

## Stage 1: feeds and builders

The build order is load-bearing (ADR 0024, 0027, 0030). [copper_stage1.py](copper_stage1.py) holds it once, as `STEPS`; `run_stage1` runs the rows marked hook, and the table below is `render_table(STEPS)`, which a test compares to this file. A manual row is never run: its check runs first, so a skipped step fails by name. A table that orders a step wrongly, or reads an artifact it does not declare, fails in `validate`.

<!-- stage1-table:begin -->
| # | Step | Run by | Command | Reads | Writes | Guard |
|---|---|---|---|---|---|---|
| 1 | baci_parse | hand | `scripts/parse/baci_parse/baci_parse_feed.py` | raw:baci | parse:baci |  |
| 2 | register_gross_baci | hand | `InputRegistries.initialize` | parse:baci | input:baci_gross | Set aside current/reexport_*.csv, copy v0/{values,quantity_recon,quantity_cv_scale}.csv into current/, register; icsg_clean refuses a netted version. |
| 3 | icsg_clean | hand | `scripts/parse/icsg_parse/icsg_clean.py --baci-version N --to-feed` | input:baci_gross, raw:icsg | input:icsg | Records N in the ICSG input's parents.json. |
| 4 | build_baci_reexport | hook | `scripts/build_baci_reexport.py --source-version N` | input:baci_gross, input:icsg | input:baci | Refuses an ICSG input parsed against another BACI version than N, or none. |
| 5 | baci_feed | hook | `scripts/baci_feed.py` | input:baci | feed:baci |  |
| 6 | build_trade_shares | hook | `scripts/build_trade_shares.py` | feed:baci, input:icsg | params:trade_shares | Refuses when the newest BACI feed run was built from an older baci input; records the BACI feed run in parents.json. |
| 7 | icsg_feed | hook | `scripts/icsg_feed.py` | input:icsg, params:trade_shares, params:ore_grade (previous build) | feed:icsg | Refuses trade-share weights whose parents.json names another BACI feed run or input version. |
| 8 | crude_ore_feed | hook | `scripts/crude_ore_feed.py` | input:crude_ore | feed:crude_ore |  |
| 9 | build_ore_grade | hand | `scripts/build_ore_grade.py` | feed:icsg, feed:crude_ore | params:ore_grade (read by icsg_feed on its next build) | Records its parents in parents.json; no guard refuses a stale grade, so rebuild it, then icsg_feed, after a feed change. |
<!-- stage1-table:end -->

`build_ore_grade` reads the finished feed runs, and `icsg_feed` reads its params: the loop is why the hook does not run it. Run it by hand after the feeds, then `icsg_feed` again.

| File | What it builds |
|---|---|
| [baci_feed.py](baci_feed.py) · [icsg_feed.py](icsg_feed.py) · [crude_ore_feed.py](crude_ore_feed.py) | The three feed runs. Each is a call of `copper_stage1.drive` on its `FeedSpec`; its `--help` text and its lock name come from its row. |
| [build_baci_reexport.py](build_baci_reexport.py) | The re-export netting of the BACI feed (ADR 0027). |
| [build_trade_shares.py](build_trade_shares.py) | The trade-share weights of ICSG's producer fan (ADR 0024). |
| [build_ore_grade.py](build_ore_grade.py) | The ore-grade parameters (ADR 0015, 0023). |

The hook and the builders have these facts beyond the table.

**Two preprocessing scripts run before the feed pipelines and write into the input registry, so their order matters:** `scripts/build_baci_reexport.py` reads the registered gross BACI version and writes a **netted** one — re-exported tonnage re-attributed from the hub to its true origin and destination, with a residual ledger beside it ([ADR 0027](../docs/adr/0027-re-exports-are-re-attributed-at-feed-time.md)) — and must run before `scripts/baci_feed.py`; `scripts/build_trade_shares.py` then builds the ICSG fan weights from that netted matrix ([ADR 0002](../docs/adr/0002-single-endpoint-rows-fan-out-not-replicate.md) option D, [ADR 0024](../docs/adr/0024-fan-domestic-leg-bounded-by-own-production.md)) and must run before `scripts/icsg_feed.py`.

**Stock changes fan by supply, not by residual.** For the signed stock-change legs (MESC, USC) the trade-share builder draws a reported change from the region's cathode supply in proportion: its own production on the domestic leg, and each partner's cathode exports to it, read from the Cathode→FU leg, on the import legs. A region with neither leaves the change to the net-stock seed. BACI's own cathode fan books all of its trade on FU, so stock-change legs carry no BACI prior ([ADR 0043](../docs/adr/0043-a-stock-change-is-drawn-from-its-regions-cathode-supply.md)).

**A non-producer's zero is reported, not missing.** Where a region ICSG covers produces none of a product that year, by its raw ICSG production, the ICSG feed says so with an **observed zero**: covered at 0 and never filled by an imputer. It sits on the region's domestic concentrate leg where the trade shares weigh it at 0, priced by the feed's own knobs `OBSERVED_ZERO_CV` and `OBSERVED_ZERO_FLOOR_KT` (`scripts/copper_feed.py`) as `σ = max(OBSERVED_ZERO_CV·|U|, OBSERVED_ZERO_FLOOR_KT)` on the usage `U` its fans distribute (the same form as the net-stock seed, but a separate pair of constants that Stage 1 sets and no sweep varies), and on the edge its own mine (MF→Concentrate) or SX-EW (SXEW→CSXEW) output would leave on, priced at `OBSERVED_ZERO_FLOOR_KT`, ICSG's reporting resolution, unless another input (crude ore, an ore grade) reports that output there. The hard balances carry the zero up the mine chain. The solver then has to settle the region's smelter intake and exports against its imports in the open. The cathode legs (#96) were measured and rejected ([ADR 0024](../docs/adr/0024-fan-domestic-leg-bounded-by-own-production.md) amendments, #76, #96, #97, #200).

> **⚠ Any change to the ICSG *or* BACI feed invalidates the trade-share weights — rebuild them.**
> `build_trade_shares.py` reads both: the netted BACI matrix *and* the ICSG feed's own production
> (`icsg_intake_production`), which is what the [ADR 0024](../docs/adr/0024-fan-domestic-leg-bounded-by-own-production.md)
> domestic bound is computed against. Fan ICSG with stale weights and that bound is applied to the
> *previous* release's production, silently. Nothing detected it — `icsg_feed.py` loaded whatever
> version was registered and printed it, with no check that it post-dated the `values.csv` it was
> fanning. This happened for four consecutive rounds and cost 6.2 percentage points of sum-row z²;
> rebuilding alone moved 21,709 kt CC from domestic residual onto import legs (REP `opt_20260922_121256_d4394c0a`, Round T). Since #53 the builder
> writes `parents.json` beside `params.csv` — the BACI feed run and the `baci`, `icsg`, `conc` and
> `eff` versions it read — and `icsg_feed.py` refuses weights whose parents differ from what is in
> force.

**Check which weights a run used.** Read `data/proc/feed/registry/<run_id>/metadata.json` → `parents.inputs.trade_shares.version`. `build_trade_shares.py` also refuses to build when the newest BACI feed run was built from an older `baci` input than the one in force (rerun `baci_feed.py` first).

**Hand runs take the stage lock.** `build_baci_reexport.py`, `build_trade_shares.py`, `build_ore_grade.py` and `icsg_clean.py` write registries, which have no locking of their own, so each takes `<data-dir>/proc/.stage.lock` like a stage function. Under the Stage 1 hook, whose `run_feed` holds it, the two builders that the hook runs join that hold (`run_feed` names its process the holder in the children's `PYSUTO_STAGE_LOCK_PID`).

## Feed preparation

[feedprep/](feedprep/) holds the library functions behind the three builders: `reexport.py`, `trade_shares.py` and `ore_grade.py`. The case supplies the labels as parameters. `run_context.py` holds `BuilderRun`, the run context of the three builders and `icsg_clean.py`: it owns the paths of one `--data-dir`, the read-only and the registering registry view, the stage lock, the newest feed run, the #53 guard and the `parents.json` write. The wheel does not ship this folder.

## Parse layer

[parse/](parse/) turns the raw sources into feed-ready tables.

- `baci_parse/baci_parse_feed.py` parses BACI.
- `icsg_parse/` parses the ICSG yearbooks in memory and writes the ICSG feed input. `icsg_clean.py --baci-version N [--to-feed] [--yearbook-dir DIR]` is its one command line. It reads the workbooks of `icsg_yearbooks.py` (`YEARBOOKS`, default `data/input/raw/ICSG_Yearbooks`) and records their sha256 in `icsg_flows_clean_parents.json`. One reader per yearbook layout (`icsg_2005.py`, `icsg_2014.py`, `icsg_2023f.py`) shares the stock and price cleaners of `yearbook_common.py`. `icsg_comb.py` and `process_icsg.py` combine the vintages and add the net additions to stock. `icsg_labels.py` holds every region label the parse renames.
- `crude_ore_parse_feed.py` parses the crude-ore dataset.

Upstream of the feed pipelines, one reader per source turns a published release into the tidy `values.csv` that a feed consumes. A source-format quirk that survives the parse looks like real data by the time it reaches the solver, and three of the last four correctness rounds were defects here rather than in the model.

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
  ([ADR 0036](../docs/adr/0036-a-renamed-type-is-a-second-stream-not-a-restatement.md)).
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
  leg ([ADR 0033](../docs/adr/0033-baci-quantity-contradicts-its-own-value.md)).

## Stages 2 to 6

The stages are subcommands of the package command, and the copper case is `--case scripts/copper.py`. `python -m pysuto run` chains them. Each subcommand reads its upstream run from an explicit flag.

| Stage | Command | Diagnostics |
|---|---|---|
| acc | `python -m pysuto acc --id copper --data-dir data` | |
| 2 | `python -m pysuto imp --case scripts/copper.py --data-dir data --feed-run-id <feed>` | |
| 3 | `python -m pysuto const ... --imp-run-id <imp>` | |
| 4 | `python -m pysuto opt ... --const-run-id <const>` | `solve-diag <opt>`, `solver-stats <opt>` |
| 5 | `python -m pysuto uncprop ... --opt-run-id <opt>` | `uncprop-diag <uncprop>` |
| 6 | `python -m pysuto psut ... --opt-run-id <opt>` | |

## Sweeps

[sweep.py](sweep.py) runs a set of chains that differ only in knob values. Declare the sweep in its USER CONFIGURATION block, where `KEEP_INTERMEDIATE` sets the pipeline's `keep_intermediate`. Use `--dry-run` first; `--resume <sweep_id>` continues a sweep. [sweep_diag.py](sweep_diag.py) scores a finished sweep.

`sweep_diag.py` scores every done point against the base chain
(#107), reading only the base's const run and the points' opt runs. Every point gets the
cross-evaluated objective `J_base_at_point`, which is each point's posterior scored under
the base QP by `Solver.objective_at` and split by family. On
`opt_20261019_171746_3272682b` against `opt_20261020_112726_2f451f31` it gives the 66,702
of #33. Every point also gets the mass moved by valuation, and by category with the
**pooled retention** by category and year. A category with a signed edge (structural
lower bound below 0) or a zero prior has no retention, only its mass moved. Further
**outcomes** are declared (`Outcome(name, measure, select, window)`, #108, #117). The
measure is `mass_moved`, `retention` (the change in pooled retention against the base,
refused over a signed edge) or `total` (the relative change of the posterior, which also
sees a knob that moves prior and posterior together), pooled over the outcome's window,
by default the base's full span. The selector is a dict over the edge table's columns or
a callable mask that must match at least one edge. `MaxAbs` takes the worst of several
and is NaN when any part is; it is scored and judged, never ranked, because its |·| folds
a one-way effect into a V. `EveryCategory(valuation)` declares one retention outcome per
category of a valuation that has a retention. A **criterion**, `Criterion(item, outcomes,
limit)`, is met at a point when every |outcome| is below its limit; its verdict counts
the done points that meet it and names the worst point, outcome and value. The script
declares every CC category, Table S16's nine stages both ways, their maxima, Round-E
(c)'s exporter retention over 2010–2019, and #108's criteria A6 (the nine stages, 0.02)
and Round-E (c) (the exporters, 0.01). Through the same edge table it reproduces the
#110 REP's Round-E numbers for `opt_20261021_121332_acc68135` →
`opt_20261021_131744_58504ad3`: Chile's Concentrate→Smelting CC export retention over
1995–2024 is 1.0205 → 1.0222, and the CC mass moved is 285,108 → 256,349 kt CC. The axes
are ranked and sized per outcome. A random sweep gets SRRC and Spearman ρ for numeric
axes and two-level list axes (in their declared order), plus the rank regression's R²;
where R² < 0.5 the ranking is read off ρ. An axis is influential when |SRRC| ≥ 0.2 with
R² ≥ 0.5 (#108's rule). Every axis gets a **swing**, the outcome's mean over the top
third of the axis's values minus its mean over the bottom third (for a list axis the
spread of its level means, signed as its SRRC, second level minus first, when it has
two), which sizes what SRRC and ρ only rank; a full grid also gets
the two-way interaction range. Every retention outcome gets a **year profile**, ranked
year by year by the same rule. The figures are SW-R-01 (sensitivity map), SW-R-02 (each
criterion outcome against its top axis), SW-R-04 (CC retention boxes), SW-R-05 (criterion
bands), SW-R-06 (year envelope) and SW-R-07 (per-year sensitivity); SW-R-03 is retired.
Gross-mass totals are dominated by the waste-rock satellite, so `mass_moved_CC` is the
scale-free one.

## Reports

[report/](report/) builds the figures and numbers of the manuscript from one reference run: `results_figs.py`, `manuscript_numbers.py`, `manuscript_checks.py`, `table3_intervals.py` (Birge-scaled intervals beside Table 3 and SI S18b) and `copper_metabolism_insights.py`. `make_logo.py` draws the logo.

## Feeds, trade and re-exports in detail

Each block names the term of the [application glossary](GLOSSARY.md) that it extends and keeps the modelling detail that the term leaves out.

**Feed semantics — ICSG vs BACI.** ([GLOSSARY.md](GLOSSARY.md))

- BACI trade is fully classified X→Y; it has no self-trade rows *at source* — but region folding
  creates **mapped self-trade** at root, so the feed is scoped to cross-region edges and never
  informs a domestic leg ([ADR 0014](../docs/adr/0014-bilateral-feeds-scoped-to-cross-region-edges.md)).
- A re-attributed leg is part observation, part inference, and carries the compounded σ ADR 0027
  defines.

**Trade-share fan weighting** ([GLOSSARY.md](GLOSSARY.md))

- A group whose imports the netting exhausted is **withheld** (left undistributed) rather than
  fanned all-domestic: its `Σ imports = 0` is constructed, not observed, so ADR 0018's condition
  does not hold.
- The split is computed in copper content via `conc`. The weighting applies only to the four
  **traded** ICSG-fanned sectors — Cathode, Concentrate, Anode, Matte. The residual also governs the
  **import-free** case: where BACI *observes* the consumer region (records any cross-region import
  into it; BACI 490 "Other Asia, nes" counts as Taiwan, [ADR
  0014](../docs/adr/0014-bilateral-feeds-scoped-to-cross-region-edges.md)), `Σ imports = 0` is a real
  observation of domestic sourcing and the residual `usage − 0 = usage` gives an all-domestic fan
  ([ADR 0018](../docs/adr/0018-import-free-fans-distribute-domestically.md)); where BACI is blind, zero
  imports carries no information and the fan stays undistributed. **The domestic leg is bounded by
  the region's own production** of the product for the sectors in `BOUND_DOMESTIC_SECTORS`
  (Concentrate; [ADR 0024](../docs/adr/0024-fan-domestic-leg-bounded-by-own-production.md)): where the
  residual exceeds what the region produced, the excess is spread over the import legs in BACI
  proportion (usage conserved) — a region cannot supply itself more than it makes, and the hard
  Flow-node balance enforces exactly that on the posterior. The bound applies only where the
  recorded imports can carry the remainder (`Σ imports ≥ residual − production`, legs at most
  doubled); import-free fans keep the ADR 0018 form and near-self-sufficient smelters (US 1997–2003)
  keep the residual, because their gap is ICSG-internal and spreading it fabricates imports instead.
- Do not read a large domestic leg as evidence of domestic mining: before ADR 0024 it was the
  BACI-vs-ICSG shortfall.

**Re-export (re-attributed leg)** ([GLOSSARY.md](GLOSSARY.md))

- The two gross border crossings would be read by the accounting structure as two statements about
  *supply origin* — the second one false, since `h` produced nothing.
- The re-attributed volume is `T = min(X, I, max(R, E))` per (product, region, year) in `CC`, where
  `R = max(0, I−U)` is the use-side reading (imports above ICSG intake) and `E = max(0, X−P)` the
  supply-side one (exports above ICSG production).
- The two caps `T ≤ X` and `T ≤ I` are the safety property: a **producer** with thin ICSG coverage
  (Kazakhstan cathode — no imports) has `T = 0` however large `E` is and is never netted. See [ADR
  0027](../docs/adr/0027-re-exports-are-re-attributed-at-feed-time.md).

**Merchanting** ([GLOSSARY.md](GLOSSARY.md))

- Both legs recorded: Switzerland concentrate, `I ≈ X`, no process.
- Inbound only: Zambia→Switzerland/Singapore/Luxembourg anode, `X ≈ 0`.
- Inbound-only legs stay gross and the QP keeps refusing them at the exporter's capacity
  ([`zambia-anode-phantom-trade`](../docs/rep/analysis_20260910_zambia-anode-phantom-trade.md)).

**Transit residual ledger** ([GLOSSARY.md](GLOSSARY.md))

- The ledger is `reexport_ledger.csv`; its label is one of `pass-through`, `partial`,
  `ceiling-relabel`, `inbound-only[/no-process]`, `producer`, `icsg-gap`, `excluded-aggregate` (ROW
  is never a hub — an aggregate of 186 economies has no warehouse), `untouched`.
- The silent clip of the fan was `max(0, Σ imports − usage)`.
- The Rotterdam effect (imports a hub never re-exports on the record) genuinely cannot be
  re-attributed from BACI alone.

**Value-implied Cu fraction** ([GLOSSARY.md](GLOSSARY.md))

- Refined cathode is ~99.99 % Cu, so its unit value *is* the copper price on that feed's own terms,
  and the ratio is what the product's recorded value implies about its recorded mass.
- The *quantity* is the field in doubt where the fraction leaves the physical band, because the
  value can be checked independently against production statistics.
- The fraction is not a grade — the same warning the **Concentrate grade** entry carries for
  `(P−U)/X`, and for the same reason. A fraction of 0.6–0.9 is not a 60–90 % concentrate; it is a
  statement that the recorded mass is two to three times too small ([ADR
  0033](../docs/adr/0033-baci-quantity-contradicts-its-own-value.md)).
- Do not flag a single leg inside a year whose *aggregate* fraction is in band: the aggregate is the
  level at which production statistics can license the claim, and lifting a leg below it fabricates
  mass. A leg an order of magnitude **below** the floor, in an exporter-year itself below the floor,
  is the opposite statement: the recorded mass is far more than the value buys, because the quantity
  is in the wrong unit or the leg is not concentrate (ADR 0033, Round Z amendment).
- Do not read 0.15–0.20 as a defect: a value is net of payables and treatment charges, so real
  concentrate sits there. Do not read a fraction ≪ 0.20 as a low grade.

**Re-import** ([GLOSSARY.md](GLOSSARY.md))

The dropped re-import volume is 467 kt CC over 1995–2024 (ADR 0027; REP `opt_20260915_111233_def72bc3`, Round L1).

**Exchange location** ([GLOSSARY.md](GLOSSARY.md))

The feed has 16 exchange-location regions.

## Grades and scrap in detail

Each block names the term of the [application glossary](GLOSSARY.md) that it extends and keeps the modelling detail that the term leaves out.

**Concentration coefficient (`conc`).** ([GLOSSARY.md](GLOSSARY.md))

- Examples of the Cu mass fraction of a sector's commodity, from the `conc` param: Cathode 0.9975,
  Anode 0.94, Matte 0.525, Concentrate 0.275.
- `Scrap` is one mixed-grade commodity with a single wide band `[0.40, 0.98]`, nominal 0.70, *not*
  two grade classes: two simultaneous hard bands on the one `Scrap/SB` node intersected to ∅ and
  collapsed all scrap ([ADR 0012](../docs/adr/0012-scrap-one-mixed-grade-commodity.md)).

**Smelter scrap · direct-to-refinery scrap.** ([GLOSSARY.md](GLOSSARY.md))

- In fifteen countries the two published figures are identical and the direct route is nil.
  Direct-to-refinery scrap is also minus any imported anode the region refines beyond its primary
  output, which enters as anode trade (Austria, #63). **Direct melt** — scrap fabricators use
  without refining — is a third quantity, outside this model's boundary ([ADR
  0030](../docs/adr/0030-secondary-smelter-copper-enters-the-chain-once.md)).
- Since [ADR 0031](../docs/adr/0031-icsg-scrap-series-anchor-their-level-not-only-their-share.md) both
  inflows are stated to the model **twice**: as a **level** (a scrap level anchor, where ICSG
  reports one) and as a **share** (the `scrap_share` band, every region). Before it only the share
  existed.
- Booking secondary refined production as a second inflow beside smelter scrap enters the copper
  twice, and the anode anchor discharges the surplus by deleting concentrate. "Secondary" is not the
  model's SEM input class when ICSG means an output classification.

**Scrap level anchor** ([GLOSSARY.md](GLOSSARY.md))

- The row exists only where a feed observed the level, which is what makes ADR 0025's σ floor
  unconditional for it. The anchor is needed because `Scrap` is an `SB` node: `Scrap→Process` edges
  are in neither output-total family, so before [ADR
  0031](../docs/adr/0031-icsg-scrap-series-anchor-their-level-not-only-their-share.md) the only statement
  about them was the `scrap_share` **band**, and a share band over a node with no throughput is
  satisfied trivially.

**Recovered vs in-situ grade.** ([GLOSSARY.md](GLOSSARY.md))

- The recovered grade is `1/factor`, the raw S&P number.
- The model's `CO`/`Ore` **CC edges are in-situ** because they are production ÷ eff, matching the
  recipe's `(1−eff)` Tailings copper.
- The grade rows are region×year-resolved and owned by the `ore_grade` params, not the global `conc`
  family ([ADR 0015](../docs/adr/0015-in-situ-ore-grades-on-allocated-ore-basis.md)). The same artifact also
  owns the region×year×route **tailings** conc (`(1−eff)` recipe copper over the process
  Mass-balance residual, per MF/SXEW route — ADR 0015 amendment); the global `conctailingsuse` row
  is retired. On the allocated basis these are *not* physical mill-head grades (Australia ~2–3 % vs
  ~0.8 % head grade).
- Applying a recovered-basis grade to an in-situ edge is a systematic 1/eff error; so is citing
  these grades against literature head grades without converting.

**Concentrate grade.** ([GLOSSARY.md](GLOSSARY.md))

- The one **global** row is 0.275, band [0.20, 0.35]. As a direct assay it may be read against
  industry figures (20–35 % Cu) as it stands.
- The grade is not region-resolved because, measured over the region-years whose books are
  physically possible, the between-region spread is 0.0117 against the 0.0375 σ the single row
  already declares (REP `opt_20260915_131115_b8bf05a9`, Round N), and the residual that looks like a regional grade is a gap in the recorded
  export **mass** ([ADR 0029](../docs/adr/0029-the-concentrate-grade-stays-global.md)).
- Where export mass is under-recorded, a region's implied `(P−U)/X` absorbs the missing tonnage and
  returns values (0.6–0.9, and negatives elsewhere) that are not grades at all.

**Grade band vs grade σ.** ([GLOSSARY.md](GLOSSARY.md))

- The `ore_grade` grade rows therefore carry `unc_type = "sd"` with an explicit `value_sd` (ADR
  0028); tailings rows still use `min_max`. The other `unc_type` mode is `pedigree` (σ = nominal ·
  Laner total CV).
- Narrowing a `min_max` band when you only meant to move the wall is a mistake to avoid.

**Grade carried past the ore feed.** ([GLOSSARY.md](GLOSSARY.md))

- The `crude_ore` feed ends in 2022; ICSG production ends in 2024.
- The carried grade has `src=carry` and a band of ±20 % instead of ±10 %; the NetworkImputer then
  derives the whole `CO→Mining→Ore→…` Mass chain from that year's production through the grade, and
  the scale totals and grade rows follow on their own.
- Running any Mass extrapolator *after* the network cascade is also to avoid: it fills the boundary
  leg only, leaves the chain behind it at flat-prior zero and drops its anchor rows.

**⚠ The grades in use are internal, not external.** ([GLOSSARY.md](GLOSSARY.md))

- The external S&P factor series
  (`data/input/params/ore_grade/current/all_integrated_est_fac_2024-07-04.csv`) is the basis of
  `ore_grade` **v1** from 2026-05.
- It enters only as a fallback where ICSG production is absent (129 rows) — even though it carries
  real 2023 values for every region the carry-forward touches. Measured 2026-09-10 (REP `opt_20260910_114200_7f4040d9`, Round I; ADR 0023): its *level*
  differs from the internal grade by up to ±8 % at the 2022/2023 seam (Mexico +7.6 %, Russia +6.0 %,
  Chile −2.7 %), its year-on-year *trend* by < 0.5 %. Using that trend for carried years
  (`g(t) = g(t−1)·factor(t−1)/factor(t)`) is an open, sub-percent option recorded in ADR 0023.
- Comparing the ore-grade series to the S&P factor without converting bases is wrong: `1/factor` is
  recovered-basis, the model is in-situ.

## Regions, vintages and zeros in detail

Each block names the term of the [application glossary](GLOSSARY.md) that it extends and keeps the modelling detail that the term leaves out.

**Observed zero** ([GLOSSARY.md](GLOSSARY.md))

The ICSG feed gives one to a **non-producer**'s domestic concentrate leg at
trade-share weight 0, priced like the **net-stock seed** on the usage its fans distribute, and to
its own SX-EW output where ICSG reports none and no other input reports SX-EW there, priced at
ICSG's reporting resolution
([ADR 0024](../docs/adr/0024-fan-domestic-leg-bounded-by-own-production.md) amendments). A zero weight
in a producer, where imports exceed usage, is a residual, not an observation, and stays imputable.

**ICSG aggregate row** ([GLOSSARY.md](GLOSSARY.md))

An example is "Scandinavia" for Sweden, Finland and Norway until 2003.

**Handover year** ([GLOSSARY.md](GLOSSARY.md))

For Scandinavia the handover year is 2004.

**`row` mask** ([GLOSSARY.md](GLOSSARY.md))

The registered input mask is `data/input/mask/row/`.

## Copper numbers behind the method pages

The method pages state each fact below in general form. A line here gives the copper form with its source: the ADR, or the REP with its run id. Each number is relative to the run that the source names. The labels of copper for the method's terms (sectors, valuations, blocks, stock-change legs) are in [Copper's labels for the method's terms](GLOSSARY.md#coppers-labels-for-the-methods-terms).

**Stage 1 and the feeds**

- **Hook.** `run_stage1` in `copper_stage1.py` runs the automatic rows of the table `STEPS` in their load-bearing order and returns the three feed run ids. The manual rows stay by hand. The hook runs its two feed-prep scripts from `scripts/`.
- **Workflow examples.** The code and command examples of the workflow use the toy case (`--case toy`). The copper form is `--case scripts/copper.py`, acc id `copper`, feeds `baci` and `crude_ore` and the sweep score script `sweep_diag.py <sweep_run_id>`. Its three `FeedSpec`s are `ICSG_SPEC`, `BACI_FEED` and `CRUDE_ORE_FEED` in `copper_feed.py`. A feed run id of copper looks like `feed_baci_20260915_105105_187857d6`.
- **Check chain from Stage 1.** Each Stage 1 of copper registers a new `trade_shares` version, its `params.csv` byte-identical and hardlinked, its `parents.json` naming the new BACI feed run. The rebuilt BACI and crude-ore feeds record the current acc version (#161).
- **Reference compare.** The reference copper chain against itself (`--base` and `--new` both `psut_20261116_141702_37174685 uncprop_20261116_141543_6be9fa25`, `--data-dir data`): eight paired runs, 1,102 arrays, identical, 1 min 30 s.
- **ROW region.** The `row_region` of copper is `"ROW"`.
- **Acc versions without roles.** `acc/copper` v4 and older declare no roles. Stages 2 to 6 compare them through the copper binding.
- **Mapped self-trade.** In the china-matte case one edge carried 0.028 kt of gross mass next to 5,678 kt of copper content (ADR 0014; REP `opt_20260902_092933_02064ce2`, mapped-self-trade fix).
- **Feed labels.** The production-based feed of copper is ICSG, its supply-use shaped trade feed is BACI. ICSG renames `Taiwan` to `Taiwan, China` from 2013 and publishes `Belgium-Luxembourg` jointly to 2013. The 2005 yearbook's `Congo` (parsed as `Congo Rep.`, Brazzaville in every later vintage) is DR Congo (ADR 0032, #85).
- **Vintages.** ICSG's vintages are the 1995, 2005, 2014, 2023 and 2025 yearbooks, BACI's are its annual releases. The ICSG flow tables persist a vintage as the column `Year_loaded_from_file`. ICSG's `Low-grade` smelter feed is folded into `Primary` by a rename (ADR 0036).
- **Feed-side algorithms.** The algorithms of copper (the BACI trade-share weights of ICSG's producer fan, the re-export netting and the ore-grade triangle; ADR 0002, 0015, 0023, 0024, 0027) live in `scripts/feedprep/` (ADR 0047, #302). `scripts/build_{trade_shares,baci_reexport,ore_grade}.py` call them. The builders and `icsg_clean.py` share `BuilderRun` (`scripts/feedprep/run_context.py`, #248).

**Stage 2**

- **Flat prior.** The ~40 k edges with σ collapsed to 0 belonged to the copper chain of the REP `analysis_optim_const_copper_20260513_091054_65b9133e_20260513_112419.md`.
- **TimeImputer scope.** The copper driver scopes the `TimeImputer` to same-region edges (ADR 0026).
- **Trade-seed.** The trade-share fan of copper distributes ICSG-CC by BACI geography, and trade-seed reads the BACI-Mass observation. BACI is a complete matrix. Before ADR 0026 the unscoped interpolator invented 9,215 Mass legs, 20,252 kt of trade, and 75 % of it survived into the posterior (ADR 0026; REP `opt_20260915_103911_38b3fffc`, Round L0).
- **Recipe labels.** Smelting and CFR consume Scrap, so `product = eff·(Concentrate/Matte + Scrap)` (ADR 0005). CP has the parallel routes CER and CSXEW. Mining and CP have no `eff` row, so the recipe writes the SEM output `PSC` of CP as 0 on every unreported region-year (ADR 0041).
- **Bounds clip.** The clipped residual of the glossary example is `Ore→SXEW = Mining→Ore − Ore→MF`, in a region with little or no SXEW.

**Stage 3**

- **Mass-balance scope.** The scope mask of copper is `massbal_scope`. Copper leaves `prior_box_k` off.
- **Satellite flow.** In copper the satellite flow is `Mining → WR` (waste rock), mass `k·Ore` from the stripping ratio, copper content zero. Unused extraction lies outside the crude-ore feed (ADR 0038).
- **Scale total.** The 0.3 kt floor is the rounding σ of the integer-kt ICSG and crude_ore values (ADR 0025).
- **Contradicted flow node.** Russia 1995: inflow 545 kt CC from ICSG concentrate use against outflow 50.8 kt CC from an under-reported ICSG refining series. The smelting chain collapsed (REP `opt_20260908_101628_420a30dc`, Round E; ADR 0019). Anode exports are produced by CFR from matte, so they raise the matte requirement (ADR 0019).
- **Anchor placement.** ICSG smelter production ÷ `eff_Smelting` is the concentrate entering `Smelting` (one stage). ICSG refined production ÷ `eff_ER` is the anode entering `ER` (one stage). Dividing the refined series by `eff_CFR·eff_ER` placed it two stages back, on the matte entering `CFR`, and so assumed that every anode a region makes is refined at home, which is false for anode and blister exporters (ADR 0021).
- **Stock changes.** The net-stock seed is `σ = max(0.01·|co-located Cathode→FU flow|, 0.3 kt)`. The stock-bound rows are in `data/input/params/stock_bounds/current/params.csv`. A seed on `PSC` at 1 % of `CP→Cathode` absorbed 272 kt/yr and was rejected (ADR 0041; REP `opt_20261005_134720_ee69cda9`, psc-mass-prior). The exchange-location `MESC` legs at σ ≈ 553 kt were a free sink (ADR 0040; REP `opt_20260930_092111_e3e0677d`, mesc-usc-stock-sink).

**Stage 4**

- **Forced deletion.** The grade cap `g` of the glossary is 0.35, the hard cone of the concentrate grade.
- **Solve times.** The Stage 4 section states the solve times of copper: 30 periods on 8 cores took about 12 min, of which the first-period probe took about 7 min (REP `opt_20261014_132742_1635b787`, issue 71, parallel solve). The later times of the section are in the sidecar of each opt run.

**Stage 6**

- **PSUT.** Copper has one producer per commodity, so the market-share PIOT and the product-by-product PIOT coincide. Its content valuation is `CC` and its `W` block is empty.
- **Region crossed.** In copper 6,486 of 6,627 `Y` edges cross regions in 2020, with cathode going into foreign final use (ADR 0037; figures of `opt_20261022_112855_928da10c`).

**Modules**

- **The case module.** The `scripts/` drivers default to `scripts/copper.py`, resolved by path. `copper` imports `copper_labels` one way. The module row of the architecture once named `copper.CASE`, `CopperImp` and `CopperConst`.

## Explorations

[explo/](explo/) holds the scripts behind the reports in `docs/rep/`. It is a frozen record: a script may not run on `main`. Read [explo/README.md](explo/README.md) before you use one.

The maintenance tools (`input_status.py`, `prune_runs.py` and others) are in [tools/](../tools/).
