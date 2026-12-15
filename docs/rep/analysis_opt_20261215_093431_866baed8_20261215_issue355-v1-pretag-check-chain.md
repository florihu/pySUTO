# Pre-tag check (#355): after the imputer σ rules (#238, #239) and the audit raises (#348), a copper check chain from Stage 1 reproduces the reference chain's 1,162 arrays bit for bit

**Run:**
- **The chain:** from Stage 1 on main 4b7be72 (the last of the three merges), in the main checkout, every knob at its default, one subcommand of `python -m pysuto` at a time, each step under the stage lock:
  - Stage 1: `feed --case scripts/copper.py --data-dir data` (the case's hook builds the three feeds): `feed_baci_20261215_091852_c806e904`, `feed_icsg_20261215_091906_462b6ac6`, `feed_crude_ore_20261215_091908_da685c76`;
  - Stage 2: `imp --feed-run-id` icsg, baci, crude_ore, with stderr to a file to count the clip warnings of the ledger: `imp_20261215_092200_97c9f4d9`;
  - Stages 3–6, each on the run before: `const_20261215_092709_55594fad` → `opt_20261215_093431_866baed8` (cold, defects, the defaults; 30/30 `solved`) → `uncprop_20261215_100554_a5386d7c`, `psut_20261215_100626_e5fdbab6`.
- **Toy:** `python -m pysuto run --case toy`, once on a `git archive` copy of 6092579 (before the merges) and once from Stage 2 on 4b7be72 with `--base` on the first chain's opt run, so both chains read the same three feed runs.
- **Tutorial:** `tools/refresh_tutorial.py` on 4b7be72.

**Against:** the reference chain 4 (`analysis_opt_20261201_123946_7fe497fc_20261201_architecture-fixes-check-chains.md`): `feed_baci_20261201_122725_b3c5c68b`, `feed_icsg_20261201_122736_269bef1a`, `feed_crude_ore_20261201_122738_50c88a2e` → `imp_20261201_122955_d445e759` → `const_20261201_123334_4205c6b1` → `opt_20261201_123946_7fe497fc` → `uncprop_20261201_130631_b321a636`, `psut_20261201_130655_b9e47ff8`.

**Chain:**
- **Code:** main 6092579 plus two merges: f7a5fdf (`fix/348-audit-raises`, #348) and 4b7be72 (`fix/238-239-imputer-sigma-rules`, #238 and #239). Each branch was reviewed on two axes (standards, spec) before its merge; the review fixes are the second commit of each branch. The suite passed on 4b7be72: 2984 passed, 1 skipped.
- **Data:** the main checkout's `data/`. 32 GB free before the chain.

**Feeds/params:** the versions of chain 4 (icsg v19, baci v35, crude_ore v3, icsg_aggregates v4; ore_grade v11; acc copper v5; conc v10, eff v4, stripping_ratio v2, stock_bounds v6, scrap_share v3), except trade_shares **v52**, which this chain's Stage 1 registered.

**Date:** 2026-12-15 · **Branch:** `diag/355-pretag-measure` · **Issues:** #355 (the measure ticket), #238, #239, #348 · **ADR:** 0004 am. 2026-12-15 (#238), 0013 am. 2026-12-15 (#239)

**Verdict:**
- **The three changes move no copper number.** Every array that chain 4 stores is identical in the new chain: 1,162 arrays. The engine clipped 0 edges, and 0 edges reached the flat prior's level-3 scale, so both σ rules are latent on copper, as predicted.
- **Only by design:** the ICSG feed's `parents.inputs` names trade_shares v52, the version this chain's own BACI feed run registered; chain 4's names v50 (#53). The `params.csv` of v50 and v52 is byte-identical (sha256 `1e8220a464c8605d…`); their `parents.json` differ only in the BACI feed run id. `compare` exits 1 on this alone.
- **The toy moves no number either:** 243 arrays of Stages 2–6 are identical before and after the merges; the toy's engine also clipped 0 edges.
- **The tutorial changes in one place beyond run ids and timings:** chapter 05 no longer shows the two figure lines that `UncPropDiag.plot()` printed, because #348 logs them now. No chapter prose names those lines.
- **#297's pre-tag gate is met.** Chain 4 stays the reference chain.

## 1. Decision items (pre-registered on #355, 2026-12-15)

| # | Rule | Ships if | Prediction | Result | Verdict |
|---|---|---|---|---|---|
| 1 | Copper arrays, every stage, against chain 4 | identical; the only difference is the ICSG feed's `parents.inputs` | identical, 1,162 arrays | identical, 1,162 arrays; only the ICSG `parents.inputs` differ (§2) | pass · prediction right |
| 2 | Clip warnings of the ledger in the new imp step | 0 | 0 | 0 (`grep -c "clipped to"` on the step's stderr) | pass · prediction right |
| 3 | Copper edges that reach flat-prior level 3 | 0 | 0 | 0: 681,231 `flat_prior_noisy_zero` fills and 0 `flat_prior` (cv·scale) fills in the imputation log of `imp_20261215_092200_97c9f4d9`. Copper's `FLAT_MODE` is `noisy_zero`, and `FlatPriorImputer.impute` returns before `_resolve_scale` in that mode | pass · prediction right |
| 4 | Toy arrays before vs after, Stages 2–6 | every difference is explained by one of the two rules | identical | identical, 243 arrays (§3); 0 clip warnings of the ledger before and after | pass · prediction right |
| 5 | Tutorial refresh | only run ids, input codes and timings change | only run ids and timings | run ids, timings, two images by the run id in their title, one stream output split in two, and two lines gone from chapter 05 by #348 (§4) | pass with one explained change · prediction wrong on chapter 05 |

Prediction 5 missed a consequence of #348 that the build already stated: a `print` in `UncPropDiag.plot()` became a log line, so a notebook cell that calls `plot()` shows two lines less.

## 2. Comparisons (`python -m pysuto compare`)

| Stage | Base (chain 4) | New | Result | Arrays |
|---|---|---|---|---|
| feed | `feed_crude_ore_20261201_122738_50c88a2e` | `feed_crude_ore_20261215_091908_da685c76` | identical | 6 |
| feed | `feed_baci_20261201_122725_b3c5c68b` | `feed_baci_20261215_091852_c806e904` | identical | 6 |
| feed | `feed_icsg_20261201_122736_269bef1a` | `feed_icsg_20261215_091906_462b6ac6` | arrays identical; `parents.inputs` differs | 7 |
| imp | `imp_20261201_122955_d445e759` | `imp_20261215_092200_97c9f4d9` | identical | 24 |
| const | `const_20261201_123334_4205c6b1` | `const_20261215_092709_55594fad` | identical | 303 |
| opt | `opt_20261201_123946_7fe497fc` | `opt_20261215_093431_866baed8` | identical | 240 |
| uncprop | `uncprop_20261201_130631_b321a636` | `uncprop_20261215_100554_a5386d7c` | identical | 210 |
| psut | `psut_20261201_130655_b9e47ff8` | `psut_20261215_100626_e5fdbab6` | identical | 366 |

The ICSG `feed.pkl` is byte-identical too. By `cmp`: the opt run's `diag/{objective_share_by_region, ranking_edges, ranking_soft_ratios, ranking_sum_rows}.csv` and the uncprop run's `diag/{birge, calibration, contraction_summary}.csv` are identical to chain 4's.

## 3. Toy chains

Both chains in one scratch data dir, the second from Stage 2 with `--base opt_20261215_091707_b1bddf36`, so the feed runs are shared.

| Stage | Before (6092579) | After (4b7be72) | Result | Arrays |
|---|---|---|---|---|
| feed | `feed_survey_20261215_091658_f716750d`, `feed_bureau_20261215_091658_4780b110`, `feed_customs_20261215_091658_2fde2d3a` | the same runs | identical | 15 |
| imp | `imp_20261215_091659_cb12a659` | `imp_20261215_091741_4050f145` | identical | 24 |
| const | `const_20261215_091706_9b8c4046` | `const_20261215_091748_e1ebdbfa` | identical | 78 |
| opt | `opt_20261215_091707_b1bddf36` | `opt_20261215_091750_fc8d0850` | identical | 40 |
| uncprop | `uncprop_20261215_091721_24d8214b` | `uncprop_20261215_091802_dd3f6ba6` | identical | 35 |
| psut | `psut_20261215_091728_bef640da` | `psut_20261215_091808_5eaae22f` | identical | 66 |

`compare` exits 0. The toy's `FlatPriorImputer` also runs in `noisy_zero` mode, so #239 is latent on it as well. Lane A's own toy chain from Stage 4 (on `fix/348-audit-raises` before its merge) was identical too: opt 40, uncprop 35, psut 66 arrays.

## 4. Tutorial refresh

`tools/refresh_tutorial.py` ran the eleven chapters in 141.2 s and left no home or temp path. A diff of every output against HEAD, with run ids, timestamps, 8-hex codes and timings masked, leaves:

| Chapter | Change | Cause |
|---|---|---|
| 01 | one image: the pixels differ only in rows 15–43, the title line | the feed run id in the title |
| 04 | the `solve_time_s` column of the solve table | timings |
| 05 | the two lines `UD-R-01 → runs/figs/…  ✓` and `UD-R-02 → …  ✓` are gone from the `plot()` cell | #348: `UncPropDiag.plot()` logs them instead of printing them |
| 06 | the millisecond field of two log lines; one Sankey image, whose pixels differ only in rows 56–70, the subtitle line | timestamps; the psut run id in the subtitle |
| 10 | one cell's stdout comes in two stream outputs, not one; the joined text is identical | how nbclient chunks the stream |

Every cell source is unchanged. `tests/test_tutorial_notebooks.py`: 48 passed.

## 5. Footprint (shell wall time, 8 cores)

| Stage | Wall, architecture-2 check chain | Wall, this chain |
|---|---|---|
| feed (the hook's three builds) | 0:34 | 0:50 |
| imp | 2:25 | 2:58 |
| const | 7:35 | 9:27 |
| opt (solve + diag) | 2:27 | 3:12 |
| uncprop (solve + diag) | 25:12 | 30:34 |
| psut | 0:05 | 0:09 |

The solve: `solve_time_s` 20.9–27.9 s (Σ 723 s), `solve_wall_s` 119.7 s, against 17.8–24.6 s (Σ 586 s) and 95.7 s on chain 4's opt run (`opt_20261201_123946_7fe497fc`). Every stage of Stages 2–5 is 21–31 % slower than in the architecture-2 check chain (`opt_20261209_103808_44826490`), Stage 3 included, which none of the three changes touches, while the arrays are identical. The full suite shared the cores during Stages 1–2. I attribute the rest to the machine (a VM) and did not re-measure; peak memory was not measured.

## 6. Runs for the maintainer

- **Under `data/`:** the eight runs of this chain and trade_shares v52. The const run takes about 0.85 GB. Pruning is the maintainer's call; keep `feed_baci_20261215_091852_c806e904` as long as trade_shares v52 is kept.
- **Not under `data/`:** the toy runs live in the session scratchpad.
- **Chain 4 stays the reference chain:** this chain reproduces it bit for bit.
