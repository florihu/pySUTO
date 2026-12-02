# Frozen record: last ran against commit 256e2e5; rerun by checking out that commit (see README.md).
"""
issue344_solver_defaults_diag.py
================================
#344: the ``Solver`` class's defaults. Item 3 of the pre-registration runs the
``docs/workflow.md`` Stage-4 example — a bare ``Solver(ClarabelBackend(), const_dir=...)``
— on a toy const run, once on the old defaults and once on the new, and compares the two
opt runs:

    bare   <data_dir> <const_run_id> <label>   run the example, print the opt run id
    score  <data_dir> <opt_before> <opt_after> print each sidecar's prior_mode and
                                               qp_variables, and Σ_t J under the cold seed

``J`` is ``PeriodQP.score``'s ``total``, scored under the cold seed for both runs, so the
two runs are judged on one objective. Items 1 and 2 are ``python -m pysuto compare``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from pysuto.clarabel_backend import ClarabelBackend          # noqa: E402
from pysuto.solver import Solver                             # noqa: E402
from pysuto.optrun import load_opt_run                       # noqa: E402
from pysuto.period import PeriodQP                           # noqa: E402


def bare(data_dir: str, const_run_id: str, label: str) -> None:
    proc   = Path(data_dir) / "proc"
    # The example's paths point at the toy's tree; every other argument keeps its default.
    solver = Solver(ClarabelBackend(), const_dir=str(proc / "const"),
                    opt_dir=str(proc / "opt"), acc_dir=str(proc / "acc"),
                    input_dir=str(Path(data_dir) / "input"))
    run    = solver.load_run(const_run_id)
    ts     = sorted(run.edge_cols_by_t)
    results = solver.solve_all(run_id=const_run_id, timesteps=ts, feasibility_check="all")
    opt_run_id = solver.persist(run_id=const_run_id, results=results,
                                output_dir=str(proc / "opt"), label=label)
    print(opt_run_id)


def _score(proc: Path, opt_run_id: str):
    run  = load_opt_run(opt_run_id, opt_dir=str(proc / "opt"),
                        const_dir=str(proc / "const"))
    meta = json.loads((proc / "opt" / opt_run_id / "metadata.json").read_text())
    cfg  = meta["stage_config"]
    per  = {t: PeriodQP(run.const_run, t, run.conditioning).score(r.F_opt)
            for t, r in sorted(run.solution.periods.items())}
    return cfg, per


def score(data_dir: str, before: str, after: str) -> None:
    proc = Path(data_dir) / "proc"
    (cfg_b, per_b), (cfg_a, per_a) = _score(proc, before), _score(proc, after)
    for name, cfg in (("before", cfg_b), ("after", cfg_a)):
        print(f"{name:7s} prior_mode={cfg.get('prior_mode')!r:8s} "
              f"qp_variables={cfg.get('qp_variables')!r}")
    print(f"{'year':6s} {'J before':>14s} {'J after':>14s} {'after/before-1':>15s}")
    for t in per_b:
        jb, ja = per_b[t]["total"], per_a[t]["total"]
        print(f"{t:6s} {jb:14.6f} {ja:14.6f} {ja / jb - 1:+15.4%}")
    tb = sum(p["total"] for p in per_b.values())
    ta = sum(p["total"] for p in per_a.values())
    print(f"{'Σ':6s} {tb:14.6f} {ta:14.6f} {ta / tb - 1:+15.4%}")
    hv = max(p["max_hard_violation"] for p in list(per_b.values()) + list(per_a.values()))
    print(f"max hard violation over both runs: {hv:.3e} kt")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"bare": bare, "score": score}[cmd](*rest)
