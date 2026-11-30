# Changelog

All notable changes to pySUTO are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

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
