"""
optim.py
========
``OptimRunRegistry`` — Stage-4 output registry.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional

import numpy as np

from pysuto._provenance import now_iso
from ._sidecar import build_sidecar
from .base import BaseOutputRegistry, pre_block_error

if TYPE_CHECKING:                                  # break Stage-4 import cycle
    from pysuto.solver import OptimResult


# Opt runs written before the QP backend split (ADR 0042) hold Clarabel's status strings
# in ``solver_status`` and no backend fields; loading maps them to the neutral statuses.
_PRE_SPLIT_STATUS  = {"Solved": "solved", "AlmostSolved": "solved_inaccurate"}
_PRE_SPLIT_BACKEND = "clarabel"

# Neutral telemetry name -> Clarabel's key in ``convergence``.
_CLARABEL_TELEMETRY_KEYS = {
    "primal_residual": "res_primal",
    "dual_residual":   "res_dual",
    "rel_gap":         "gap_rel",
    "abs_gap":         "gap_abs",
}


def telemetry_from_convergence(convergence: dict, backend: str) -> dict:
    """Derive the neutral telemetry of a period from its backend's ``convergence`` dict.

    This is the one place that reads Clarabel's key names from a stored ``convergence``
    dict. A run written before the
    ``telemetry`` record (or by another backend) maps through it: a missing float is nan,
    a missing flag False.

    Parameters
    ----------
    convergence : dict
        The backend's final info snapshot of the period.
    backend : str
        The backend name; only ``clarabel`` has a key map.

    Returns
    -------
    dict
        ``primal_residual``, ``dual_residual``, ``rel_gap``, ``abs_gap`` (float) and
        ``reused``, ``cold_restart`` (bool).
    """
    conv = convergence if backend == _PRE_SPLIT_BACKEND and convergence else {}
    nan = float("nan")
    out = {k: float(conv.get(src, nan)) for k, src in _CLARABEL_TELEMETRY_KEYS.items()}
    out["reused"]       = bool(conv.get("reused", False))
    out["cold_restart"] = bool(conv.get("cold_restart", False))
    return out


class OptimRunRegistry(BaseOutputRegistry):
    """Stage-4 registry — one run = one persisted ``dict[ts, OptimResult]``.

    Per-run directory layout::

        data/proc/opt/
        ├── registry.json
        └── opt_<ts>_<code>/
            ├── metadata.json          ← harmonized sidecar
            └── timesteps/
                └── t_{label}.npz      (F_opt, eps_opt, c_star, residuals, cols_t, rows_t)

    Per-timestep diagnostics (objective, iterations, solver_status,
    convergence) live in the sidecar's ``stage_summary.per_timestep``
    so ``load_sidecar`` is enough to rebuild the dashboard without
    touching the arrays.

    Parameters
    ----------
    storage_dir : str, default "data/proc/opt"
        The storage directory; created if missing, and its index is loaded.
    """

    STAGE = "opt"

    def __init__(self, storage_dir: str = "data/proc/opt") -> None:
        super().__init__(storage_dir=storage_dir)
        Path(storage_dir).mkdir(parents=True, exist_ok=True)
        self.load_index()

    def register(
        self,
        results: "dict[str, OptimResult]",
        *,
        parents:       dict,
        stage_config:  Optional[dict] = None,
        stage_summary: Optional[dict] = None,
        label:         str = "",
    ) -> str:
        """Persist a Stage-4 run: mint the run id, write the files, update the index.

        Parameters
        ----------
        results : dict of str to OptimResult
            The result of each period, by period label.
        parents : dict
            ``{"inputs": {}, "upstream": {"const_run_id": "..."}}``.
        stage_config : dict, optional
            Settings for the sidecar.
        stage_summary : dict, optional
            Summary for the sidecar. The registry adds the ordered ``timesteps`` list
            and, when the summary has no ``per_timestep`` entry, one built from the
            results.
        label : str, default ""
            The human label of the run.

        Returns
        -------
        str
            The run id.
        """
        run_id     = self._new_run_id()
        created_at = now_iso()
        run_dir    = self._make_run_dir(run_id)
        ts_dir     = os.path.join(run_dir, "timesteps")
        Path(ts_dir).mkdir(parents=True, exist_ok=True)

        # ── 1. per-timestep arrays ────────────────────────────────────
        for t, res in results.items():
            arrays = {
                "F_opt":     res.F_opt,
                "eps_opt":   res.eps_opt,
                "c_star":    res.c_star,
                "residuals": res.residuals,
            }
            if res.iter_history is not None:
                arrays["iter_history"] = res.iter_history
            # The year-local result carries the global index arrays of its period.
            arrays["cols_t"] = res.cols_t
            arrays["rows_t"] = res.rows_t
            arrays["a_prior"] = res.a_prior
            np.savez(os.path.join(ts_dir, f"t_{t}.npz"), **arrays)

        # ── 2. summary (caller's per_timestep + ordered keys) ─────────
        summary = (stage_summary or {}) | {"timesteps": list(results.keys())}
        if "per_timestep" not in summary:
            summary["per_timestep"] = {
                t: {
                    "objective":     res.objective,
                    "iterations":    res.iterations,
                    "solve_time_s":  res.solve_time_s,
                    "solver_status": res.solver_status,
                    "convergence":   res.convergence,
                    "backend":       res.backend,
                    "backend_status": res.backend_status,
                    "telemetry":     res.telemetry,
                }
                for t, res in results.items()
            }

        # ── 3. sidecar ────────────────────────────────────────────────
        sidecar = build_sidecar(
            run_id        = run_id,
            stage         = self.STAGE,
            label         = label,
            created_at    = created_at,
            parents       = parents,
            stage_config  = stage_config,
            stage_summary = summary,
        )
        self._write_sidecar(run_dir, sidecar)

        # ── 4. index ──────────────────────────────────────────────────
        self._add_entry(run_id=run_id, label=label, created_at=created_at)
        self.save()
        return run_id

    def load(self, run_id: str) -> "dict[str, OptimResult]":
        """Reconstruct the result of each period from its arrays and the sidecar.

        Parameters
        ----------
        run_id : str
            The run id.

        Returns
        -------
        dict of str to OptimResult
            The result of each period, by period label.

        Raises
        ------
        KeyError
            If the run is not in the registry, or the sidecar lacks the solve record of
            a period.
        ValueError
            If the run is stored in the format before the year-local blocks.
        """
        from pysuto.solver import OptimResult        # lazy: break cycle
        if run_id not in self._index:
            raise KeyError(f"Optim run '{run_id}' not in registry")

        run_dir = os.path.join(self.storage_dir, run_id)
        ts_dir  = os.path.join(run_dir, "timesteps")
        sidecar = self._read_sidecar(run_id)
        summary = sidecar.get("stage_summary", {})
        per_ts  = summary.get("per_timestep", {})

        results: Dict[str, "OptimResult"] = {}
        for t in summary.get("timesteps", []):
            npz = np.load(os.path.join(ts_dir, f"t_{t}.npz"))
            for name in ("cols_t", "rows_t", "a_prior"):
                if name not in npz.files:
                    raise pre_block_error("opt", run_id, f"{name} in period {t!r}")
            per = per_ts[t]          # a KeyError names a sidecar without its solve record
            status = str(per.get("solver_status", ""))
            if "backend" in per:
                backend, backend_status = str(per["backend"]), str(per.get("backend_status", ""))
            else:                                    # written before ADR 0042
                backend, backend_status = _PRE_SPLIT_BACKEND, status
                status = _PRE_SPLIT_STATUS.get(status, status)
            convergence = dict(per["convergence"])
            telemetry = per.get("telemetry")
            if telemetry is None:                    # written before the telemetry record
                telemetry = telemetry_from_convergence(convergence, backend)
            results[t] = OptimResult(
                timestep      = t,
                F_opt         = npz["F_opt"],
                eps_opt       = npz["eps_opt"],
                c_star        = npz["c_star"],
                residuals     = npz["residuals"],
                objective     = float(per["objective"]),
                iterations    = int(per["iterations"]),
                solve_time_s  = float(per["solve_time_s"]),
                solver_status = status,
                convergence   = convergence,
                iter_history  = npz["iter_history"] if "iter_history" in npz.files else None,
                cols_t        = npz["cols_t"],
                rows_t        = npz["rows_t"],
                a_prior       = npz["a_prior"],
                backend        = backend,
                backend_status = backend_status,
                telemetry      = dict(telemetry),
            )
        return results

