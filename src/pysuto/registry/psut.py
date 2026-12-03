"""
psut.py
=======
``PsutRunRegistry`` — Stage-6 output registry.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import pandas as pd

from pysuto.logging import get_logger

from pysuto._provenance import now_iso
from ._sidecar import build_sidecar
from .base import BaseOutputRegistry, write_parquet

if TYPE_CHECKING:                                  # break Stage-6 import cycle
    from pysuto.psut import PSUT

_log = get_logger("pysuto.registry.psut")

# The copper case's boundary labels, bound here for the one artefact that needs them: a
# run persisted before roles (#119) has no role column in its nodes.parquet.
_LEGACY_BOUNDARY_ROLES = {"Nature": "nature", "SEM": "secondary", "FD": "final_demand"}


def _legacy_roles(nodes: pd.DataFrame) -> list:
    """The boundary-role value of each node of a pre-roles run, ``None`` on a Process or
    Flow node.

    Raises
    ------
    ValueError
        If the ``entity_sub`` of an SB node is not one of the legacy bindings: a role
        is never guessed.
    """
    sb = nodes["entity"] == "SB"
    unknown = sorted(set(nodes.loc[sb, "entity_sub"].astype(str))
                     - set(_LEGACY_BOUNDARY_ROLES))
    if unknown:
        raise ValueError(f"nodes persisted before roles (#119) carry SB label(s) "
                         f"{unknown} outside the copper case's "
                         f"{sorted(_LEGACY_BOUNDARY_ROLES)}: no role can be bound")
    return [_LEGACY_BOUNDARY_ROLES[s] if is_sb else None
            for s, is_sb in zip(nodes["entity_sub"], sb)]


class PsutRunRegistry(BaseOutputRegistry):
    """Stage-6 registry — one run = one persisted tidy :class:`~pysuto.psut.PSUT`.

    Per-run directory layout::

        data/proc/psut/
        ├── registry.json
        └── psut_<ts>_<code>/
            ├── metadata.json            ← harmonized sidecar
            ├── nodes.parquet            ← node universe the views are labelled from
            │                              (with each SB node's boundary ``role``)
            └── timesteps/
                └── t_{period}.parquet   ← the tidy rows of that period

    ``stage_config`` records the valuations, the primary valuation, the
    valuations' unit labels (``valuation_units``), the blocks materialised and
    the aggregation steps applied (empty for the structure's own resolution);
    ``stage_summary.per_timestep`` the row count and the
    value total per valuation and block, so ``load_sidecar`` alone says what a
    run holds. ``parents.upstream``
    carries ``opt_run_id`` (and ``const_run_id``), ``parents.inputs.acc``
    the accounting structure id.

    Parameters
    ----------
    storage_dir : str, default "data/proc/psut"
        The storage directory; created if missing, and its index is loaded.
    """

    STAGE = "psut"

    def __init__(self, storage_dir: str = "data/proc/psut") -> None:
        super().__init__(storage_dir=storage_dir)
        Path(storage_dir).mkdir(parents=True, exist_ok=True)
        self.load_index()

    def register(
        self,
        psut: "PSUT",
        *,
        parents:       dict,
        stage_config:  Optional[dict] = None,
        stage_summary: Optional[dict] = None,
        label:         str = "",
    ) -> str:
        """Persist a Stage-6 run: mint the run id, write the files, update the index.

        The method writes one parquet file per period and the node universe.

        Parameters
        ----------
        psut : PSUT
            The tidy table to persist.
        parents : dict
            ``{"inputs": {"acc": {"id": ...}}, "upstream": {"opt_run_id": ...,
            "const_run_id": ...}}``.
        stage_config : dict, optional
            Settings for the sidecar; the registry adds the valuations, blocks and
            aggregation steps.
        stage_summary : dict, optional
            Summary for the sidecar. The registry adds the periods and, when the
            summary has no ``per_timestep`` entry, the row counts and value totals.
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

        # ── 1. per-period tidy rows + node universe ───────────────────
        periods = psut.periods()
        per_timestep = {}
        for t in periods:
            rows = psut.table[psut.table["period"] == t]
            write_parquet(rows, os.path.join(ts_dir, f"t_{t}.parquet"), index=False)
            per_timestep[t] = {
                "n_rows":       int(len(rows)),
                "val_by_block": {
                    v: {b: float(x) for b, x in g.groupby("block")["val"].sum().items()}
                    for v, g in rows.groupby("valuation")
                },
            }
        write_parquet(psut.nodes, os.path.join(run_dir, "nodes.parquet"), index=False)

        # ── 2. config + summary ───────────────────────────────────────
        config  = (stage_config or {}) | {
            "valuations": list(psut.valuations),
            "primary":    psut.primary,
            "blocks":     sorted(psut.table["block"].unique().tolist()),
            "aggregation": list(psut.aggregation),
            "valuation_units": dict(psut.valuation_units),
        }
        summary = (stage_summary or {}) | {"timesteps": periods}
        if "per_timestep" not in summary:
            summary["per_timestep"] = per_timestep

        # ── 3. sidecar ────────────────────────────────────────────────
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

    def load(self, run_id: str) -> "PSUT":
        """Reconstruct a :class:`~pysuto.psut.PSUT` from the parquet files and sidecar.

        Parameters
        ----------
        run_id : str
            The run id.

        Returns
        -------
        PSUT
            The tidy table with its provenance.

        Raises
        ------
        KeyError
            If the run is not in the registry.
        """
        from pysuto.psut import PSUT                 # lazy: break cycle
        from pysuto.tidyview import Provenance
        if run_id not in self._index:
            raise KeyError(f"PSUT run '{run_id}' not in registry")

        run_dir = os.path.join(self.storage_dir, run_id)
        ts_dir  = os.path.join(run_dir, "timesteps")
        sidecar = self._read_sidecar(run_id)
        summary = sidecar.get("stage_summary", {})
        config  = sidecar.get("stage_config", {})
        parents = sidecar.get("parents", {})
        acc_ref = parents.get("inputs", {}).get("acc", {})

        frames = [pd.read_parquet(os.path.join(ts_dir, f"t_{t}.parquet"))
                  for t in summary.get("timesteps", [])]
        nodes  = pd.read_parquet(os.path.join(run_dir, "nodes.parquet"))
        if "role" not in nodes.columns:
            # Persisted before roles (#119): bind the copper case's boundary labels.
            nodes["role"] = _legacy_roles(nodes)
            _log.warning("PSUT run %s predates roles (#119): bound its SB nodes' roles "
                         "from the copper case's entity_sub labels", run_id)

        # Slice-1 sidecars (one valuation) carried a single ``valuation`` key.
        valuations = list(config.get("valuations") or [config.get("valuation", "")])
        primary    = str(config.get("primary") or valuations[0])
        return PSUT(
            pd.concat(frames, ignore_index=True),
            nodes,
            valuations   = valuations,
            primary      = primary,
            valuation_units = config.get("valuation_units") or {},
            provenance   = Provenance(
                acc_id       = str(acc_ref.get("id", "")),
                acc_ref      = acc_ref,
                opt_run_id   = parents.get("upstream", {}).get("opt_run_id"),
                const_run_id = parents.get("upstream", {}).get("const_run_id"),
                aggregation  = config.get("aggregation") or (),
            ),
        )

    def load_sidecar(self, run_id: str) -> dict:
        """Return the run's ``metadata.json``.

        Parameters
        ----------
        run_id : str
            The run id.

        Returns
        -------
        dict
            The sidecar payload.

        Raises
        ------
        KeyError
            If the id is not in the index.
        """
        if run_id not in self._index:
            raise KeyError(f"PSUT run '{run_id}' not in registry")
        return self._read_sidecar(run_id)
