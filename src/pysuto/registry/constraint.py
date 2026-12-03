"""
constraint.py
=============
``ConstraintRunRegistry`` — Stage-3 output registry.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._sidecar import build_sidecar
from .base import BaseOutputRegistry, pre_block_error, write_parquet

if TYPE_CHECKING:                                  # break Stage-3 import cycle
    from pysuto.constraints import ConstraintRun


class ConstraintRunRegistry(BaseOutputRegistry):
    """Stage-3 registry — one run = one persisted ``ConstraintRun``.

    Per-run directory layout::

        data/proc/const/
        ├── registry.json
        └── const_<ts>_<code>/
            ├── metadata.json     ← harmonized sidecar (parents/config/summary)
            ├── G.npz
            ├── row_meta.parquet
            ├── a0.npy
            ├── sigma_a.npy
            ├── u.npy
            ├── l.npy
            ├── blocks/
            │   ├── g_{label}.npz   ← per-t G block (sparse)
            │   └── edge_cols.npz   ← per-t global edge_id column indices
            └── timesteps/
                └── t_{label}.npz

    Lives in ``pysuto.registry`` (not ``pysuto.constraints``) so all
    output registries share one home; the cycle with ``ConstraintRun``
    (defined in ``pysuto.constraints``) is broken via ``TYPE_CHECKING``
    + a lazy import inside :meth:`load`.

    Parameters
    ----------
    storage_dir : str, default "data/proc/const"
        The storage directory; created if missing, and its index is loaded.
    """

    STAGE = "const"

    def __init__(self, storage_dir: str = "data/proc/const"):
        super().__init__(storage_dir=storage_dir)
        Path(storage_dir).mkdir(parents=True, exist_ok=True)
        self.load_index()

    def register(
        self,
        run: "ConstraintRun",
        *,
        parents:       Optional[dict] = None,
        stage_config:  Optional[dict] = None,
        stage_summary: Optional[dict] = None,
    ) -> None:
        """Persist a run and append its four-field entry to the index.

        Parameters
        ----------
        run : ConstraintRun
            The run to persist.
        parents : dict, optional
            ``{"inputs": {...}, "upstream": {...}}``. When omitted, it is
            ``{"inputs": {"acc": {"id": run.acc_id}}, "upstream": {"imp_run_id":
            run.agg_id}}``.
        stage_config : dict, optional
            Settings for the sidecar; the registry adds the Lp exponent ``p``.
        stage_summary : dict, optional
            Summary for the sidecar; the registry adds the row and edge counts and
            the periods.
        """
        run_dir     = self._make_run_dir(run.run_id)
        ts_dir      = os.path.join(run_dir, "timesteps")
        blocks_dir  = os.path.join(run_dir, "blocks")
        Path(ts_dir).mkdir(parents=True, exist_ok=True)

        sp.save_npz(os.path.join(run_dir, "G.npz"), run.G)
        write_parquet(run.row_meta, os.path.join(run_dir, "row_meta.parquet"), index=False)
        np.save(os.path.join(run_dir, "a0.npy"),      run.a0)
        np.save(os.path.join(run_dir, "sigma_a.npy"), run.sigma_a)
        np.save(os.path.join(run_dir, "u.npy"),       run.u)
        np.save(os.path.join(run_dir, "l.npy"),       run.l)

        for ts_label, td in run.timestep_data.items():
            np.savez(os.path.join(ts_dir, f"t_{ts_label}.npz"),
                     c=td["c"], sigma_c=td["sigma_c"], a_prior=td["a_prior"])

        Path(blocks_dir).mkdir(parents=True, exist_ok=True)
        for ts_label, G_t in run.G_blocks.items():
            sp.save_npz(os.path.join(blocks_dir, f"g_{ts_label}.npz"), G_t)
        np.savez(
            os.path.join(blocks_dir, "edge_cols.npz"),
            **{t: cols for t, cols in run.edge_cols_by_t.items()},
        )

        if parents is None:
            parents = {
                "inputs":   {"acc": {"id": run.acc_id}},
                "upstream": {"imp_run_id": run.agg_id} if run.agg_id else {},
            }

        summary = (stage_summary or {}) | {
            "n_rows":    int(run.G.shape[0]),
            "n_edges":   int(run.G.shape[1]),
            "timesteps": list(run.timestep_data.keys()),
        }
        config = (stage_config or {}) | {"p": run._p}

        sidecar = build_sidecar(
            run_id        = run.run_id,
            stage         = self.STAGE,
            label         = run.label,
            created_at    = run.created_at,
            parents       = parents,
            stage_config  = config,
            stage_summary = summary,
        )
        self._write_sidecar(run_dir, sidecar)

        self._add_entry(
            run_id     = run.run_id,
            label      = run.label,
            created_at = run.created_at,
        )
        self.save()

    def load(self, run_id: str) -> "ConstraintRun":
        """Reconstruct a ``ConstraintRun`` from its files and sidecar.

        Parameters
        ----------
        run_id : str
            The run id.

        Returns
        -------
        ConstraintRun
            The run.

        Raises
        ------
        KeyError
            If the run is not in the registry, or its sidecar records no ``p``.
        ValueError
            If the run is stored in the format before the year-local blocks.
        """
        from pysuto.constraints import ConstraintRun   # lazy: break cycle
        if run_id not in self._index:
            raise KeyError(f"Run '{run_id}' not in registry")
        run_dir = os.path.join(self.storage_dir, run_id)
        ts_dir  = os.path.join(run_dir, "timesteps")

        G        = sp.load_npz(os.path.join(run_dir, "G.npz"))
        row_meta = pd.read_parquet(os.path.join(run_dir, "row_meta.parquet"))
        if "sense" not in row_meta.columns:
            raise pre_block_error("const", run_id, "`sense` column in row_meta")
        a0       = np.load(os.path.join(run_dir, "a0.npy"))
        sigma_a  = np.load(os.path.join(run_dir, "sigma_a.npy"))
        u        = np.load(os.path.join(run_dir, "u.npy"))
        l        = np.load(os.path.join(run_dir, "l.npy"))

        sidecar  = self._read_sidecar(run_id)
        summary  = sidecar.get("stage_summary", {})
        config   = sidecar.get("stage_config", {})
        parents  = sidecar.get("parents", {})
        acc_ref  = parents.get("inputs", {}).get("acc", {})
        acc_id   = acc_ref.get("id") or ""
        agg_id   = (parents.get("upstream", {}).get("imp_run_id")) or ""
        if "p" not in config:
            raise KeyError(f"const run {run_id}: sidecar stage_config records no p; "
                           f"the Lp exponent has no silent fallback")

        ts_data: dict[str, dict] = {}
        for ts_label in summary.get("timesteps", []):
            npz = np.load(os.path.join(ts_dir, f"t_{ts_label}.npz"))
            if "a_prior" not in npz.files:
                raise pre_block_error("const", run_id, f"a_prior in period {ts_label!r}")
            ts_data[ts_label] = {"c": npz["c"], "sigma_c": npz["sigma_c"],
                                 "a_prior": npz["a_prior"]}

        blocks_dir = os.path.join(run_dir, "blocks")
        G_blocks:       dict[str, sp.csr_matrix] = {}
        edge_cols_by_t: dict[str, np.ndarray]    = {}
        edge_cols_path = os.path.join(blocks_dir, "edge_cols.npz")
        if not os.path.exists(edge_cols_path):
            raise pre_block_error("const", run_id, "blocks/ directory")
        ec_npz = np.load(edge_cols_path)
        for ts_label in summary.get("timesteps", []):
            G_blocks[ts_label] = sp.load_npz(
                os.path.join(blocks_dir, f"g_{ts_label}.npz"),
            )
            edge_cols_by_t[ts_label] = ec_npz[ts_label]

        return ConstraintRun(
            G              = G,
            row_meta       = row_meta,
            a0             = a0,
            sigma_a        = sigma_a,
            u              = u,
            l              = l,
            timestep_data  = ts_data,
            run_id         = run_id,
            acc_id         = acc_id,
            agg_id         = agg_id,
            created_at     = sidecar.get("created_at", ""),
            label          = sidecar.get("label", ""),
            _p             = float(config["p"]),
            G_blocks       = G_blocks,
            edge_cols_by_t = edge_cols_by_t,
            acc_ref        = dict(acc_ref),
        )

    def summary_df(self) -> pd.DataFrame:
        """Summarise the registered runs, one row per run.

        Returns
        -------
        pandas.DataFrame
            The index fields with each run's parents, sizes, periods and ``p``;
            empty for an empty registry.
        """
        if not self._index:
            return pd.DataFrame()
        rows = []
        for run_id, entry in self._index.items():
            row = entry.to_index_dict()
            try:
                sc = self._read_sidecar(run_id)
                row.update({
                    "agg_id":     (sc.get("parents", {})
                                       .get("upstream", {})
                                       .get("imp_run_id", "")),
                    "acc_id":     (sc.get("parents", {})
                                       .get("inputs", {})
                                       .get("acc", {})
                                       .get("id", "")),
                    "n_rows":     sc.get("stage_summary", {}).get("n_rows"),
                    "n_edges":    sc.get("stage_summary", {}).get("n_edges"),
                    "timesteps":  sc.get("stage_summary", {}).get("timesteps", []),
                    "p":          sc.get("stage_config", {}).get("p"),
                })
            except Exception as exc:
                warnings.warn(f"Could not load sidecar for '{run_id}': {exc}")
            rows.append(row)
        return pd.DataFrame(rows)
