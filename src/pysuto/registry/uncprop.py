"""
uncprop.py
==========
``UncPropRunRegistry`` — Stage-5 output registry.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

from pysuto._provenance import now_iso
from ._sidecar import build_sidecar
from .base import BaseOutputRegistry

if TYPE_CHECKING:                                  # break Stage-5 import cycle
    from pysuto.uncprop import UncPropResult


class UncPropRunRegistry(BaseOutputRegistry):
    """Stage-5 registry — one run = one persisted ``UncPropResult``.

    Per-run directory layout::

        data/proc/uncprop/
        ├── registry.json
        └── uncprop_<ts>_<code>/
            ├── metadata.json                ← harmonized sidecar
            └── timesteps/
                └── t_{label}.npz            (sigma_a_star, lower, upper
                                      [, cols_t, bound_active, lower_bound, keep])

    Diagnostics scalars and counts (:class:`pysuto.uncprop.PeriodDiagnostics`) live
    in the sidecar's ``stage_summary.per_timestep``
    so ``load_sidecar`` alone reconstructs a trace-contraction dashboard without
    touching the arrays. ``a*`` is *not* persisted here — readers join on
    the upstream ``opt_run_id`` recorded in ``parents.upstream``.

    Parameters
    ----------
    storage_dir : str, default "data/proc/uncprop"
        The storage directory; created if missing, and its index is loaded.
    """

    STAGE = "uncprop"

    def __init__(self, storage_dir: str = "data/proc/uncprop") -> None:
        super().__init__(storage_dir=storage_dir)
        Path(storage_dir).mkdir(parents=True, exist_ok=True)
        self.load_index()

    def register(
        self,
        result: "UncPropResult",
        *,
        parents:       dict,
        stage_config:  Optional[dict] = None,
        stage_summary: Optional[dict] = None,
        label:         str = "",
    ) -> str:
        """Persist a Stage-5 run: mint the run id, write the files, update the index.

        Parameters
        ----------
        result : UncPropResult
            The result to persist.
        parents : dict
            ``{"inputs": {}, "upstream": {"opt_run_id": ..., "const_run_id": ...}}``.
        stage_config : dict, optional
            Settings for the sidecar; the registry adds the method and ``alpha``.
        stage_summary : dict, optional
            Summary for the sidecar. The registry adds the ordered ``timesteps`` list
            and, when the summary has no ``per_timestep`` entry, one built from the
            diagnostics.
        label : str, default ""
            The human label of the run.

        Returns
        -------
        str
            The run id.
        """
        from pysuto.uncprop import YEAR_ARRAYS   # lazy: break cycle
        run_id     = self._new_run_id()
        created_at = now_iso()
        run_dir    = self._make_run_dir(run_id)
        ts_dir     = os.path.join(run_dir, "timesteps")
        Path(ts_dir).mkdir(parents=True, exist_ok=True)

        # ── 1. per-timestep arrays ────────────────────────────────────
        for t, ts in result.per_timestep.items():
            arrays = {
                "sigma_a_star": ts.sigma_a_star,
                "lower":        ts.lower,
                "upper":        ts.upper,
            }
            # A year carries its cols_t and active set; a run written without the active set is re-run.
            for name in YEAR_ARRAYS:
                if getattr(ts, name) is not None:
                    arrays[name] = getattr(ts, name)
            np.savez(os.path.join(ts_dir, f"t_{t}.npz"), **arrays)

        # ── 2. summary (caller's per_timestep + ordered keys) ─────────
        summary = (stage_summary or {}) | {"timesteps": list(result.per_timestep.keys())}
        if "per_timestep" not in summary:
            summary["per_timestep"] = {
                t: ts.diagnostics.as_dict() for t, ts in result.per_timestep.items()
            }

        # ── 3. sidecar ────────────────────────────────────────────────
        config = (stage_config or {}) | {
            "method": result.method,
            "alpha":  result.alpha,
        }
        sidecar = build_sidecar(
            run_id        = run_id,
            stage         = self.STAGE,
            label         = label,
            created_at    = created_at,
            parents       = parents,
            stage_config  = config,
            stage_summary = summary,
        )
        self._write_sidecar(run_dir, sidecar)

        # ── 4. index ──────────────────────────────────────────────────
        self._add_entry(run_id=run_id, label=label, created_at=created_at)
        self.save()
        return run_id

    def load(self, run_id: str) -> "UncPropResult":
        """Reconstruct an ``UncPropResult`` from its arrays and the sidecar.

        Parameters
        ----------
        run_id : str
            The run id.

        Returns
        -------
        UncPropResult
            The result.

        Raises
        ------
        KeyError
            If the run is not in the registry, or its sidecar records no ``alpha``.
        """
        from pysuto.uncprop import (   # lazy: break cycle
            YEAR_ARRAYS, PeriodDiagnostics, UncPropResult, UncPropTimestep,
        )
        if run_id not in self._index:
            raise KeyError(f"UncProp run '{run_id}' not in registry")

        run_dir = os.path.join(self.storage_dir, run_id)
        ts_dir  = os.path.join(run_dir, "timesteps")
        sidecar = self._read_sidecar(run_id)
        summary = sidecar.get("stage_summary", {})
        config  = sidecar.get("stage_config", {})
        per_ts  = summary.get("per_timestep", {})

        per_timestep: dict[str, UncPropTimestep] = {}
        for t in summary.get("timesteps", []):
            npz = np.load(os.path.join(ts_dir, f"t_{t}.npz"))
            per_timestep[t] = UncPropTimestep(
                timestep     = t,
                sigma_a_star = npz["sigma_a_star"],
                lower        = npz["lower"],
                upper        = npz["upper"],
                diagnostics  = PeriodDiagnostics.from_dict(per_ts.get(t, {})),
                **{name: (npz[name] if name in npz.files else None)
                   for name in YEAR_ARRAYS},
            )

        return UncPropResult(
            method       = str(config.get("method", "")),
            alpha        = float(config["alpha"]),
            per_timestep = per_timestep,
        )

