# Milestone `architecture fixes` (#244–#272, #228): four copper check chains reproduce the reference chain's 1,102 arrays bit for bit, and Stage 5 adds 60 arrays by design

**Run:**
- **The chains:** one stage at a time under the stage lock, in the main checkout, every knob at its default. Each ran from a frozen `git archive` copy of main (`PYTHONPATH` set to it), step by step through the subcommands of `python -m pysuto` (#244), each step under `/usr/bin/time`:
  - Stage 1: `feed --case scripts/copper.py --data-dir data` (the case's hook builds the three feeds);
  - Stage 2: `imp --feed-run-id` icsg, baci, crude_ore, the reference imp's feed order;
  - Stages 3–6: `const`, `opt` (cold, the default), `uncprop`, `psut`, each on the run before.
- **Chain 1, from Stage 2** on main 9579fb9 (#249 merged), `python -m pysuto run --case scripts/copper.py --data-dir data --from imp --to psut --base opt_20261126_113417_8cc954ed`: `imp_20261130_143544_7dd70dc4` → `const_20261130_143936_1279c365` → `opt_20261130_144704_06f42afc` → `uncprop_20261130_160959_eb45e7c0`, `psut_20261130_161024_fb77b1ab`.
- **Chain 2, from Stage 1** on main a041fc2 (16 more tickets and the lock fix of §2): `feed_baci_20261201_101609_ef353f52`, `feed_icsg_20261201_101623_bc3f1ccb`, `feed_crude_ore_20261201_101625_5afb6fef` → `imp_20261201_101911_f48f0cf5` → `const_20261201_102314_191dfb3b` → `opt_20261201_103048_666428bb` → `uncprop_20261201_112756_c992d68a`, `psut_20261201_112821_f21c3f3c`.
- **Chain 3, from Stage 1** on main 0229b52 (11 more tickets): `feed_baci_20261201_113039_3594a4a4`, `feed_icsg_20261201_113050_c6f39b9d`, `feed_crude_ore_20261201_113052_e1fa9947` → `imp_20261201_113310_8108afbb` → `const_20261201_113651_aa7cb8ae` → `opt_20261201_114317_ae043bd6` → `uncprop_20261201_121705_389cc86f`, `psut_20261201_121729_6a65b93e`.
- **Chain 4, from Stage 1** on main 15136f6, the milestone's final code, with no other process running: `feed_baci_20261201_122725_b3c5c68b`, `feed_icsg_20261201_122736_269bef1a`, `feed_crude_ore_20261201_122738_50c88a2e` → `imp_20261201_122955_d445e759` → `const_20261201_123334_4205c6b1` → `opt_20261201_123946_7fe497fc` (30/30 `solved`, `solve_time_s` 17.8–24.6 s, Σ 586 s, `solve_wall_s` 96) → `uncprop_20261201_130631_b321a636`, `psut_20261201_130655_b9e47ff8`.
- **Toy:** every lane compared `python -m pysuto run --case toy` on its branch against main before its merge: identical, 248 arrays (258 after #256).

**Against:** the reference chain of the 0.1.1 gate (`analysis_opt_20261126_113417_8cc954ed_20261126_release-0.1.1-check-chain.md`): `feed_baci_20261126_112225_eda8a4f6`, `feed_icsg_20261126_112247_d34680dd`, `feed_crude_ore_20261126_112238_5bef373b` → `imp_20261126_112452_9ba27f09` → `const_20261126_112812_c8b383de` → `opt_20261126_113417_8cc954ed` → `uncprop_20261126_120006_505e439d`, `psut_20261126_120030_6f510674`. The 11-24 reference opt `opt_20261124_141714_e2892160` is no longer on disk; the gate chain is identical to it on 1,102 arrays.

**Chain:**
- **Code:** v0.1.1 (8094569) plus the milestone's 30 merges and the lock fix, all reviewed on two axes (standards, spec) before each merge. The suite passed on the merged mains: 23496db 2691, 0229b52 2733, 15136f6 2728 passed (6 skipped each).
- **Data:** the main checkout's `data/`. 26 GB free before chain 3, 22 GB after chain 4.

**Feeds/params (chain 4):** icsg v19, baci v35, crude_ore v3, icsg_aggregates v4; ore_grade v11; trade_shares **v50**, registered by this Stage 1; acc copper v5; conc v10, eff v4, stripping_ratio v2, stock_bounds v6, scrap_share v3. `input_status.py`: every `current/` matches its latest registered version.

**Date:** 2026-12-01 · **Branch:** `feat/arch-milestone-close` · **Issues:** milestone `architecture fixes` (#244–#272, #228) · **ADR:** none (the milestone changes structure, not a recorded decision)

**Verdict:**
- **The milestone moves no number.** In all four chains, every array the reference chain stores is identical: 1,102 arrays.
- **Only by design:**
  - from #256 on (chains 3 and 4), Stage 5 also stores each year's `lower_bound` and `keep`: 60 arrays only in new;
  - in the chains from Stage 1, the ICSG feed's `parents.inputs` names the `trade_shares` version that chain's own BACI feed run registered (v48, v49, v50 for v47; #53). The `params.csv` of v47 and v50 is byte-identical (sha256 `1e8220a464c8605d…`).
  - `compare` exits 1 on these alone.
- **The diag tables are unchanged:** the four Stage-4 tables and the three Stage-5 tables of chains 3 and 4 are byte-identical to the reference runs'.
- **Footprint (§3):** on a quiet machine, each stage's wall time and peak memory are within 10 % of the 0.1.1 gate's.
- **Found by chain 2 and fixed (§2):** a stage step run by hand refused the builder scripts its Stage 1 hook starts.

## 1. Comparisons (`python -m pysuto compare`)

| Chain | Code | Covers | Result | Arrays |
|---|---|---|---|---|
| 1, from Stage 2 | 9579fb9 | #249 | exit 0, identical | 1,102 |
| 2, from Stage 1 | a041fc2 | #244–#248, #250–#255, #257–#259, #263, #265, lock fix | identical; the ICSG feed's `parents.inputs` differs | 1,102 |
| 3, from Stage 1 | 0229b52 | #256, #260–#262, #264, #266–#269, #271, #272 | identical; 60 uncprop arrays only in new; the ICSG feed's `parents.inputs` differs | 1,102 + 60 |
| 4, from Stage 1 | 15136f6 | #270, #228; the whole milestone | as chain 3 | 1,102 + 60 |

The 1,102 arrays: feeds 6 + 6 + 7, imp 24, const 303, opt 240, uncprop 150, psut 366. Chains 3 and 4 also compare each opt run's `diag/{objective_share_by_region, ranking_edges, ranking_soft_ratios, ranking_sum_rows}.csv` and each uncprop run's `diag/{birge, calibration, contraction_summary}.csv` with the reference runs' by `cmp`: all identical.

## 2. The regression chain 2 found

The first try of chain 2, on main 5862af2, stopped at the feed step with `LockHeld`. `python -m pysuto feed` held the stage lock, and the builder scripts that copper's Stage 1 hook starts took the lock in turn: they were refused. Before #244, the hook ran under a driver that let its children join. Nothing was written to `data/`. The fix (`fix/stage-lock-children`, 2aaa62a and 7752711, with tests) lets the processes a step starts join its hold; #261 later moved the lock into the stage functions with the same join, and its review found and fixed a second gap (another thread of the holding process could join). Chains 2–4 ran Stage 1 through `python -m pysuto feed` on the fixed code.

## 3. Footprint (`/usr/bin/time`, 8 cores)

Before: the 0.1.1 gate's chain. After: chain 4, the only chain with no lane's suite sharing the cores (chain 2's uncprop took 56:34 and chain 3's 33:16 under that load).

| Stage | Wall, before | Wall, after | Peak RSS, before | Peak RSS, after |
|---|---|---|---|---|
| feed (the hook's three builds) | 0:37 | 0:37 | 9.0 GB | 9.0 GB |
| imp | 2:24 | 2:37 | 4.4 GB | 4.8 GB |
| const | 7:28 | 7:51 | 7.4 GB | 7.9 GB |
| opt (solve + diag) | 2:27 | 2:31 | 6.3 GB | 6.7 GB |
| uncprop (solve + diag) | 25:19 | 26:14 | 9.4 GB | 9.3 GB |
| psut | 0:05 | 0:06 | 0.8 GB | 0.8 GB |

The gate ran the Stage 1 hook through `python -m pysuto run --from feed --to feed` and Stage 2 by the old driver script, and three toy chains shared its cores during Stages 1–2.

## 4. Runs for the maintainer

- **Under `data/`:** the runs of chains 1–4 listed above, and trade_shares v48–v50. Each const run takes about 0.85 GB; four of them are new. Pruning is the maintainer's call; keep the BACI feed run a trade_shares version names as long as that version is kept.
- **Not under `data/`:** the toy runs live in the session scratchpad.
- **Deleted after these measurements (2026-12-01):** a mistaken run of the old `tools/prune_runs.py` deleted the reference chain's `opt_20261126_113417_8cc954ed` and `const_20261126_112812_c8b383de`, chain 1's `opt_20261130_144704_06f42afc` and `const_20261130_143936_1279c365`, `opt_20261125_130229_1d9a2849` and `const_20261125_125441_d3bccc0b` (the check chain of #302), and one opt run not identified; no copy exists. The comparisons above ran before the deletion. **Chain 4 is the reference chain from now on:** `opt_20261201_123946_7fe497fc`, `const_20261201_123334_4205c6b1`, `uncprop_20261201_130631_b321a636`, `psut_20261201_130655_b9e47ff8`; it reproduces the deleted reference bit for bit. The const runs of chains 2 and 3 were pruned on purpose, by the fixed tool.
