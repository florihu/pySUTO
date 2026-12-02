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

## Feed preparation

[feedprep/](feedprep/) holds the library functions behind the three builders: `reexport.py`, `trade_shares.py` and `ore_grade.py`. The case supplies the labels as parameters. `run_context.py` holds `BuilderRun`, the run context of the three builders and `icsg_clean.py`: it owns the paths of one `--data-dir`, the read-only and the registering registry view, the stage lock, the newest feed run, the #53 guard and the `parents.json` write. The wheel does not ship this folder.

## Parse layer

[parse/](parse/) turns the raw sources into feed-ready tables.

- `baci_parse/baci_parse_feed.py` parses BACI.
- `icsg_parse/` parses the ICSG yearbooks in memory and writes the ICSG feed input. `icsg_clean.py --baci-version N [--to-feed] [--yearbook-dir DIR]` is its one command line. It reads the workbooks of `icsg_yearbooks.py` (`YEARBOOKS`, default `data/input/raw/ICSG_Yearbooks`) and records their sha256 in `icsg_flows_clean_parents.json`. One reader per yearbook layout (`icsg_2005.py`, `icsg_2014.py`, `icsg_2023f.py`) shares the stock and price cleaners of `yearbook_common.py`. `icsg_comb.py` and `process_icsg.py` combine the vintages and add the net additions to stock. `icsg_labels.py` holds every region label the parse renames.
- `crude_ore_parse_feed.py` parses the crude-ore dataset.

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

[sweep.py](sweep.py) runs a set of chains that differ only in knob values. Use `--dry-run` first. [sweep_diag.py](sweep_diag.py) scores a finished sweep.

## Reports

[report/](report/) builds the figures and numbers of the manuscript from one reference run: `results_figs.py`, `manuscript_numbers.py`, `manuscript_checks.py`, `table3_intervals.py` and `copper_metabolism_insights.py`. `make_logo.py` draws the logo.

## Explorations

[explo/](explo/) holds the scripts behind the reports in `docs/rep/`. It is a frozen record: a script may not run on `main`. Read [explo/README.md](explo/README.md) before you use one.

The maintenance tools (`input_status.py`, `prune_runs.py` and others) are in [tools/](../tools/).
