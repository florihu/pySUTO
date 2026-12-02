# Genuine per-period warm-start prior chain (a_prior(t) = a_post(t-1))

**Status:** accepted

The solver was always documented as warm-starting the prior across time
(`a_0(0) = f_agg`, `a_0(t) = a*(t-1)`), but in the **block path** the carry-forward
was a silent no-op. After each year the solver wrote `a_0_t_global[cols_t] = F_opt_t`
into the **same** global columns it had just read — and the per-year `cols_t` tile
the global edge vector **disjointly** (30 × 28482 = 854460 = E, consecutive-year
intersection 0). So a later year never read the write: every year optimised against
the conditioned Stage-3 `f_agg`, which is itself time-replicated
(`a0[1995] == a0[2024]` exactly). The temporal smoothing the model claimed to do was
not happening. It surfaced while fixing two diagnostics: SD-T-05 pooled the whole
854 460-entry vector (`n=854460`, identical across years) and SD-T-07's
prior-vs-posterior columns for non-first years collapsed onto the diagonal because the
"prior" (the reassembled posterior) equalled the posterior.

## Decision

Make the warm-start real and per-period, and store it explicitly:

- `a_prior(t0) = f_agg` (cold seed); `a_prior(t>0) = a_post(t-1)` **aligned by edge
  template** `(from_id, to_id, valuation)`, which lives on `AccountingStructure`
  (`edge_template_code` / `warm_start_gather`). All years share the identical 28482
  templates, so the gather is a clean 1:1 map (positional in practice).
- The per-period cold seed is stored on `ConstraintRun.timestep_data[t]["a_prior"]`;
  the *actually-used* `a_prior(t)` is stored on `OptimResult.a_prior`. Diagnostics read
  the prior directly instead of reconstructing it.
- `Solver(prior_mode='warm'|'cold')` (named `ClarabelSolver` when this was written) chooses the regime
  at init; the class default is `warm` (`cold` since the 2026-12-02 amendment below). Every driver defaults to `cold` — `run_solver.py
  --prior-mode` and `stages.run_opt` — since cold years are independent QPs solved concurrently
  (#70); the sidecar's `prior_mode` records what a run used (corrected by #223).
  σ_a is still conditioned once from the cold prior — the mean drifts, the precision
  does not.
- The legacy KKT-factorisation-reuse local `warm_start` is renamed `reuse_factorization`
  to end the collision with the *prior* warm-start.

## Considered options

- **Stage-3 prior `a0` sliced per year (cold, honest to the old solve).** Rejected: it
  documents the no-op as intended rather than fixing it, and discards the temporal
  smoothing the model is built around.
- **Reconstruct `a*(t-1)` only in the diagnostics, leave the solver alone.** Rejected:
  the plot would show a prior the optimisation never used — misleading.

## Consequences

- **Solved results change.** Every warm year now genuinely depends on the previous
  year's posterior; existing opt runs must be re-solved. Objective values look very
  different (larger `|a_prior|` ⇒ large negative reported objective — the omitted QP
  constant — not a convergence problem).
- The legacy full-vector solve path has no per-year `cols` and cannot replicate the
  year-local chain; path-equivalence with the block path is only defined under
  `prior_mode='cold'`.
- `ConstraintRun.a0` is now vestigial (the global time-replicated cold vector);
  `a_prior_global` is the accessor for the global cold prior. See GLOSSARY.md
  *a_prior (warm-start prior)*.

## Amendment (2026-12-02, #235)

The `Solver` class default becomes `prior_mode='cold'` (and `qp_variables='defects'`, the
drivers' value), so a bare `Solver(...)` agrees with `stages.run_opt` and Stage 5 no longer
warns on it. The warm chain stays available as `prior_mode='warm'`. Shipped on measurement
(#344): the driver-run chains are bit-identical (copper `opt_20261202_101847_d7b25d85`
against `opt_20261201_123946_7fe497fc`, 240 arrays; the toy chain from Stage 4), and only a
bare `Solver(...)` call changes, the `docs/workflow.md` example's Σ J under the cold seed
falling from 87,991.6 to 116.7 on the toy (`opt_20261202_101630_20c59d89` against
`opt_20261202_095054_28cd7251`).
