# Milestone `architecture 2` (#273–#277): a copper check chain from Stage 1 reproduces the reference chain's 1,162 arrays bit for bit

**Run:**
- **The chain:** from Stage 1 on main ebf01a8 (the milestone's last merge), in the main checkout, every knob at its default, one step at a time through the subcommands of `python -m pysuto`, each step under the stage lock:
  - Stage 1: `feed --case scripts/copper.py --data-dir data` (the case's hook builds the three feeds): `feed_baci_20261209_102618_bfff8312`, `feed_icsg_20261209_102628_be16741b`, `feed_crude_ore_20261209_102630_da0078be`;
  - Stage 2: `imp --feed-run-id` icsg, baci, crude_ore: `imp_20261209_102836_556dd4cf`;
  - Stages 3–6, each on the run before: `const_20261209_103202_62630b83` → `opt_20261209_103808_44826490` (cold, the default; 30/30 `solved`, `solve_time_s` 17.3–24.4 s, Σ 580 s, `solve_wall_s` 94.4) → `uncprop_20261209_110350_cb95fd5a`, `psut_20261209_110413_7e4b749c`.
- **Toy:** every lane compared `python -m pysuto run --case toy` on its branch against main e40e44f before its merge: identical, 258 arrays.

**Against:** the reference chain 4 (`analysis_opt_20261201_123946_7fe497fc_20261201_architecture-fixes-check-chains.md`): `feed_baci_20261201_122725_b3c5c68b`, `feed_icsg_20261201_122736_269bef1a`, `feed_crude_ore_20261201_122738_50c88a2e` → `imp_20261201_122955_d445e759` → `const_20261201_123334_4205c6b1` → `opt_20261201_123946_7fe497fc` → `uncprop_20261201_130631_b321a636`, `psut_20261201_130655_b9e47ff8`.

**Chain:**
- **Code:** main e40e44f plus the milestone's five merges (bbe5a18 #276, 3b7df9f #274, 5a8bd17 #277, a9b7691 #273, ebf01a8 #275), each reviewed on two axes (standards, spec) before its merge. The suite passed on ebf01a8: 2971 passed, 1 skipped.
- **Data:** the main checkout's `data/`. 35 GB free before the chain, 32 GB after.

**Feeds/params:** icsg v19, baci v35, crude_ore v3, icsg_aggregates v4; ore_grade v11; trade_shares **v51**, registered by this Stage 1; acc copper v5; conc v10, eff v4, stripping_ratio v2, stock_bounds v6, scrap_share v3.

**Date:** 2026-12-09 · **Branch:** `chore/arch2-tutorial-refresh` · **Issues:** milestone `architecture 2` (#273–#277) · **ADR:** 0037 am. (#277), 0042 (#275)

**Verdict:**
- **The milestone moves no number.** Every array that chain 4 stores is identical in the new chain: 1,162 arrays.
- **Only by design:** the ICSG feed's `parents.inputs` names trade_shares v51, the version this chain's own BACI feed run registered; chain 4's names v50 (#53). The `params.csv` of v50 and v51 is byte-identical (sha256 `1e8220a464c8605d…`); their `parents.json` differ only in the BACI feed run id. `compare` exits 1 on this alone.
- **The diag tables are unchanged:** the four Stage-4 tables and the three Stage-5 tables are byte-identical to chain 4's.
- **The persisted format changes in two places, and old runs still read (§2):** a feed run keeps its computed values in `stage_summary.propagation` (#273), and an opt run records the solver's `telemetry` per year (#275).

## 1. Comparisons (`python -m pysuto compare`)

| Stage | Base (chain 4) | New | Result | Arrays |
|---|---|---|---|---|
| feed | `feed_crude_ore_20261201_122738_50c88a2e` | `feed_crude_ore_20261209_102630_da0078be` | identical | 6 |
| feed | `feed_baci_20261201_122725_b3c5c68b` | `feed_baci_20261209_102618_bfff8312` | identical | 6 |
| feed | `feed_icsg_20261201_122736_269bef1a` | `feed_icsg_20261209_102628_be16741b` | arrays identical; `parents.inputs` differs | 7 |
| imp | `imp_20261201_122955_d445e759` | `imp_20261209_102836_556dd4cf` | identical | 24 |
| const | `const_20261201_123334_4205c6b1` | `const_20261209_103202_62630b83` | identical | 303 |
| opt | `opt_20261201_123946_7fe497fc` | `opt_20261209_103808_44826490` | identical | 240 |
| uncprop | `uncprop_20261201_130631_b321a636` | `uncprop_20261209_110350_cb95fd5a` | identical | 210 |
| psut | `psut_20261201_130655_b9e47ff8` | `psut_20261209_110413_7e4b749c` | identical | 366 |

The ICSG `feed.pkl` is byte-identical too. By `cmp`: the opt run's `diag/{objective_share_by_region, ranking_edges, ranking_soft_ratios, ranking_sum_rows}.csv` and the uncprop run's `diag/{birge, calibration, contraction_summary}.csv` are identical to chain 4's.

## 2. Copper checks of each change

Each check ran on chain 4's runs, read-only on `data/`. The #274 tables and the #277 views ran once with a `git archive` copy of e40e44f and once with ebf01a8; the other checks ran with ebf01a8 only.

| Issue | Change | Check | Result |
|---|---|---|---|
| #273 | `DataFeed` is gone; `cv_total`, `F_root_sum` and `sigma_root_mean` move from `feed_metadata` to `stage_summary.propagation` | `propagation_summary` on the three feed runs of chain 4 (old layout) and of the new chain | the old runs read through `feed_metadata`, the new ones through `stage_summary.propagation`; the three values are equal in each pair |
| #274 | one lazy prior residual `G·a0 − c`; `ConstDiagnostic.from_saved` loads through the registry | `ConstStatsDiagnostic` tables of 1995 and 2024; `from_saved` on every const run on disk | tables byte-identical; all six const runs load |
| #275 | `QPResult` reports neutral telemetry; `SolverDiag` reads only it | SD-R-01 (residual panel) of chain 4's opt run, which has no `telemetry` block | renders; the primal residual is finite in 30 of 30 years; the new opt sidecar holds `telemetry` for every year |
| #276 | `BaseUncProp` is gone; `KalmanUncProp` is the one Stage 5 class | the chain's uncprop run | 210 arrays and three diag tables identical (§1) |
| #277 | the `level` flag of `PSUT.to_piot` is gone | `table`, `A`, `L` and `footprint("E")` of chain 4's PSUT, `to_piot(level="L")` against `to_piot()` | exactly identical |

The tutorial refresh (`tools/refresh_tutorial.py`, 92.7 s for the eleven chapters) changes only run ids and timings; two images change, by a run id in their title. The strict docs build passes.

## 3. Footprint (shell wall time, 8 cores)

Before: chain 4 (`/usr/bin/time`). After: this chain, timed by the shell around each step; peak memory was not measured. The tutorial refresh shared the cores during Stages 1–2.

| Stage | Wall, chain 4 | Wall, this chain |
|---|---|---|
| feed (the hook's three builds) | 0:37 | 0:34 |
| imp | 2:37 | 2:25 |
| const | 7:51 | 7:35 |
| opt (solve + diag) | 2:31 | 2:27 |
| uncprop (solve + diag) | 26:14 | 25:12 |
| psut | 0:06 | 0:05 |

## 4. Runs for the maintainer

- **Under `data/`:** the eight runs of this chain and trade_shares v51. The const run takes about 0.85 GB. Pruning is the maintainer's call; keep `feed_baci_20261209_102618_bfff8312` as long as trade_shares v51 is kept.
- **Not under `data/`:** the toy runs live in the session scratchpad.
- **Chain 4 stays the reference chain:** this chain reproduces it bit for bit.
