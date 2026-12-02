# #344: the `Solver` class's cold and defects defaults leave the toy and copper chains bit-identical and change only a bare `Solver(...)` call

**Run:**
- **Code:** main 256e2e5, the milestone `surface freeze` with #235 merged (6397b1b). The copper runs used a frozen `git archive` copy of 256e2e5 (`PYTHONPATH` set to it); the toy runs used the main checkout at 256e2e5.
- **Toy (item 1):** `python -m pysuto run --case toy --from opt --to psut --base opt_20261202_095004_770e2c8c --data-dir <scratch>/toy344` → `opt_20261202_101611_62e8cfce` → `uncprop_20261202_101621_b4ebea3c`, `psut_20261202_101625_9f146f23`.
- **Copper (item 2):** `python -m pysuto opt --case scripts/copper.py --data-dir data --const-run-id const_20261201_123334_4205c6b1` → `opt_20261202_101847_d7b25d85` (30/30 `solved`, `solve_time_s` 19.1–25.0 s, Σ 636 s, `solve_wall_s` 102.6, while the test suite ran beside it).
- **Bare call (item 3):** `scripts/explo/issue344_solver_defaults_diag.py bare <scratch>/toy344 const_20261202_095003_b5fff656 …` → `opt_20261202_101630_20c59d89`; scored with `… score <scratch>/toy344 opt_20261202_095054_28cd7251 opt_20261202_101630_20c59d89`.

**Against:**
- **Toy:** a toy chain on main 6de241d (the class still warm and flows): `imp_20261202_094957_6bc209c3` → `const_20261202_095003_b5fff656` → `opt_20261202_095004_770e2c8c` → `uncprop_20261202_095014_0c23103b`, `psut_20261202_095019_1176f4b5`.
- **Copper:** chain 4, the reference chain: `opt_20261201_123946_7fe497fc` on `const_20261201_123334_4205c6b1`.
- **Bare call:** `opt_20261202_095054_28cd7251`, the same example on 6de241d.

**Chain:** copper chain 4 (`feed_baci_20261201_122725_b3c5c68b`, `feed_icsg_20261201_122736_269bef1a`, `feed_crude_ore_20261201_122738_50c88a2e` → `imp_20261201_122955_d445e759` → `const_20261201_123334_4205c6b1`); the toy chain above, from `python -m pysuto run --case toy` (its inputs are built in code).

**Feeds/params:** chain 4's: icsg v19, baci v35, crude_ore v3, icsg_aggregates v4; ore_grade v11; trade_shares v50; acc copper v5; conc v10, eff v4, stripping_ratio v2, stock_bounds v6, scrap_share v3. `tools/input_status.py`: every `current/` matches its latest registered version.

**Date:** 2026-12-02 · **Branch:** `diag/sf-344-solver-defaults-measure` · **Issues:** #344 (measures #235) · **ADR:** 0009 (amendment of 2026-12-02)

**Verdict:**
- **Shipped.** The class defaults move no number of a driver-run chain. The toy chain from Stage 4 and the copper opt on chain 4's const are identical to their bases (items 1 and 2).
- **Only a bare `Solver(...)` call changes, as intended.** The `docs/workflow.md` example on the toy now runs cold and defects. Its Σ J under the cold seed falls from 87,991.6 to 116.7: −99.87 % vs `opt_20261202_095054_28cd7251`.
- **All three predictions were right.**

## 1. Pre-registered items

The pre-registration is the step-1 comment of #344 (2026-12-02), posted before the first run on the new defaults.

| # | Item | Rule | Result | Pass |
|---|---|---|---|---|
| 1 | Toy chain from Stage 4, new vs base | `compare` exits 0 on every paired run | exit 0, chains identical: opt 40, uncprop 35, psut 66 arrays (and the shared feed, imp, const) | yes |
| 2 | Copper opt on `const_20261201_123334_4205c6b1`, new vs `opt_20261201_123946_7fe497fc` | `compare` exits 0 | exit 0, chains identical: opt 240 arrays (and the shared const 303, imp 24, feeds 19) | yes |
| 3 | Bare `Solver(...)` call, after vs before | reported | below | — |

**Item 3.** J is `PeriodQP.score`'s `total` under the cold seed, the same objective for both runs. The before run minimises J against the warm prior, so the cold-seed score is not its own objective.

| | before `opt_20261202_095054_28cd7251` | after `opt_20261202_101630_20c59d89` |
|---|---|---|
| `prior_mode` | warm | cold |
| `qp_variables` | flows | defects |
| J 2001 | 19.134 | 19.134 |
| J 2002 | 1,194.582 | 16.935 |
| J 2003 | 51,285.389 | 49.160 |
| J 2004 | 26,777.710 | 15.319 |
| J 2005 | 8,714.814 | 16.180 |
| **Σ J** | **87,991.630** | **116.728** (−99.87 % vs before) |

2001 is equal because a warm run's first year takes the cold seed. The largest hard-row breach over both runs is 3.6e-12 kt.

## 2. Predictions

| Prediction | Result | Right |
|---|---|---|
| **P1:** item 1 identical; the toy driver passes `PRIOR_MODE` and `QP_VARIABLES` (flows, from the case's `driver_knobs`) explicitly | identical; the toy opt sidecar records `qp_variables` flows and `case_knobs` `{QP_VARIABLES: flows}` | yes |
| **P2:** item 2 identical; `run_opt` passes both from the knobs | identical | yes |
| **P3:** before warm/flows, after cold/defects; Σ J after ≈ 116.7, ≈ −99.9 % vs before; each year's J agrees with `opt_20261202_095004_770e2c8c` to `rtol` 1e-6, not bit for bit | Σ J 116.728, −99.87 %; per-year J relative difference ≤ 1.9e-13; `F_opt` agrees to `rtol` 1e-6 in every year but not bitwise (max \|ΔF\| 3.9e-6 kt, 2002), because the forms differ | yes |

## 3. What a caller sees

- **Every driver:** no change. `stages.run_opt`, the toy and toy-extension hooks and the sweeps pass `prior_mode` and `qp_variables` explicitly.
- **`SweepStatsDiagnostic._solver`:** builds a bare `Solver` but calls only `load_run` and reads stored opt results, so its output does not move.
- **A bare `Solver(...)`:** now cold, defects and `n_workers = 1`. A caller that wants the warm chain passes `prior_mode="warm"`. Stage 5 no longer warns on the `docs/workflow.md` example.

## 4. The milestone's check chain

The four tickets of milestone `surface freeze` were merged into main 256e2e5:
- #340: one wildcard set, and the four NA-token readers;
- #342: the `psut --primary` flag deleted;
- #347: the renames `StockChangeLeg` and `defect_rank`;
- #235: the class defaults.

#340 changes readers of Stages 2 and 3, and #347 renames a class that copper's Stage 2 builds. So one copper chain from Stage 2 checks the milestone. It ran from the frozen copy of 256e2e5:

- **Command:** `python -m pysuto run --case scripts/copper.py --data-dir data --from imp --to psut --base opt_20261201_123946_7fe497fc`.
- **Chain:** `imp_20261202_102147_1f70340d` → `const_20261202_102523_32c23509` → `opt_20261202_103129_68d1debc` (30/30 `solved`, `solve_time_s` 17.3–24.3 s, Σ 578 s, `solve_wall_s` 94.0) → `uncprop_20261202_105742_fbf31417`, `psut_20261202_105806_fae99e3a`.
- **`compare`** against chain 4's leaves (`psut_20261201_130655_b9e47ff8`, `uncprop_20261201_130631_b321a636`): exit 0, chains identical. That covers 1,162 arrays: feeds 19, imp 24, const 303, opt 240, uncprop 210, psut 366.
- **#342 on copper:** `psut --set PRIMARY=Mass` on main 24c870c (`psut_20261202_100831_d477e9e4`) is identical to `psut --primary Mass` on 6de241d (`psut_20261202_095119_0c4b3fdd`). Both ran on `opt_20261201_123946_7fe497fc`: 366 psut arrays, and both sidecars record `primary` Mass.
- **The milestone moves no copper number.** Chain 4 stays the reference chain.
