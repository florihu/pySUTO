"""
base.py
=======
``BaseOutputRegistry`` — shared scaffolding for the output registries.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

from pysuto._provenance import now_iso
from ._sidecar import (
    RegistryEntry,
    build_sidecar,
    json_dump,
    json_load,
    make_run_id,
)


# JupyterLite's drive (Pyodide, platform emscripten) is the one file system where
# ``to_parquet(path)`` leaves a file of 0 bytes: pandas opens the path, lets pyarrow write
# to it by name, and then closes its own empty handle last, which the drive writes back.
IN_BROWSER = sys.platform == "emscripten"


def write_parquet(frame, path, **kwargs) -> None:
    """Write ``frame`` to ``path`` as ``frame.to_parquet(path, **kwargs)`` does.

    In the browser the bytes are made in memory and written once, so the file keeps them.
    Raises ``OSError`` when the folder of ``path`` is missing.
    """
    if not IN_BROWSER:
        frame.to_parquet(path, **kwargs)
        return
    buffer = io.BytesIO()
    frame.to_parquet(buffer, **kwargs)
    Path(path).write_bytes(buffer.getvalue())


def pre_block_error(stage: str, run_id: str, missing: str) -> ValueError:
    """The one refusal of a run stored in the format before the year-local blocks."""
    return ValueError(
        f"{stage} run {run_id!r} is in the format before the year-local blocks: it has "
        f"no {missing}. This version reads only the block format; pysuto 0.1.1 reads "
        f"the older one"
    )


class BaseOutputRegistry:
    """Shared scaffolding for the output registries.

    Owns:
      * the harmonized run-id format (``{stage}_{ts}_{code}``),
      * the trimmed top-level ``registry.json`` (4 fields per entry),
      * the per-run ``metadata.json`` sidecar IO,
      * the container protocol (``[]``, ``in``, ``len``, iter).

    Concrete subclasses set :attr:`STAGE` and provide stage-specific
    ``register()`` / ``load_*`` logic that calls
    :meth:`_persist_run_dir` / :meth:`_write_sidecar` underneath.
    """

    STAGE: str = ""
    REGISTRY_FILENAME = "registry.json"
    SIDECAR_FILENAME  = "metadata.json"

    def __init__(self, storage_dir: str) -> None:
        if not self.STAGE:
            raise NotImplementedError(f"{type(self).__name__}.STAGE not set")
        self.storage_dir = storage_dir
        self._index: Dict[str, RegistryEntry] = {}
        self._index_path = os.path.join(storage_dir, self.REGISTRY_FILENAME)

    # ── lifecycle ─────────────────────────────────────────────────────

    def load_index(self) -> None:
        """Load the trimmed index from ``{storage_dir}/registry.json``.

        Missing file is a no-op (fresh registry).
        """
        if not os.path.exists(self._index_path):
            self._index = {}
            return
        raw = json_load(self._index_path)
        self._index = {
            k: RegistryEntry.from_index_dict(v, storage_dir=self.storage_dir)
            for k, v in raw.items()
        }

    def save(self) -> None:
        """Flush the trimmed index to ``{storage_dir}/registry.json``."""
        Path(self.storage_dir).mkdir(parents=True, exist_ok=True)
        json_dump(
            {k: v.to_index_dict() for k, v in self._index.items()},
            self._index_path,
        )

    # ── registration scaffolding ──────────────────────────────────────

    def _new_run_id(self) -> str:
        return make_run_id(self.STAGE)

    def _make_run_dir(self, run_id: str) -> str:
        run_dir = os.path.join(self.storage_dir, run_id)
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        return run_dir

    def _write_sidecar(self, run_dir: str, payload: dict) -> str:
        path = os.path.join(run_dir, self.SIDECAR_FILENAME)
        json_dump(payload, path)
        return path

    def _read_sidecar(self, run_id: str) -> dict:
        run_dir = os.path.join(self.storage_dir, run_id)
        return json_load(os.path.join(run_dir, self.SIDECAR_FILENAME))

    def load_sidecar(self, run_id: str) -> dict:
        """The run's ``metadata.json``; ``KeyError`` for an id not in the index."""
        if run_id not in self._index:
            raise KeyError(f"{self.STAGE} run '{run_id}' not in registry")
        return self._read_sidecar(run_id)

    def adopt(
        self,
        *,
        parents:    dict,
        run_id:     Optional[str] = None,
        label:      str           = "",
        created_at: Optional[str] = None,
    ) -> str:
        """Register a sidecar-only run and return its run id.

        Makes the run dir, writes the sidecar (:func:`build_sidecar`, stage
        :attr:`STAGE`), adds the index entry and saves the index. The run's files
        go into ``self[run_id].run_dir``. ``stage_config`` is empty: it does not
        hold the keys a stage's ``register`` derives from a result. A feed run
        needs an explicit ``run_id`` (``feed_<id>_...``). ``ValueError`` for a run
        id already in the index."""
        run_id = run_id or self._new_run_id()
        if run_id in self._index:
            raise ValueError(f"{self.STAGE} run '{run_id}' is already registered")
        created_at = created_at or now_iso()
        self._write_sidecar(self._make_run_dir(run_id), build_sidecar(
            run_id=run_id, stage=self.STAGE, label=label, created_at=created_at,
            parents=parents))
        self._add_entry(run_id=run_id, label=label, created_at=created_at)
        self.save()
        return run_id

    def _add_entry(
        self,
        *,
        run_id:     str,
        label:      str,
        created_at: str,
    ) -> RegistryEntry:
        entry = RegistryEntry(
            run_id     = run_id,
            stage      = self.STAGE,
            label      = label,
            created_at = created_at,
            run_dir    = os.path.join(self.storage_dir, run_id),
        )
        self._index[run_id] = entry
        return entry

    # ── container protocol ────────────────────────────────────────────

    def __getitem__(self, run_id: str) -> RegistryEntry:
        return self._index[run_id]

    def __contains__(self, run_id: str) -> bool:
        return run_id in self._index

    def __len__(self) -> int:
        return len(self._index)

    def __iter__(self):
        return iter(self._index)

    def run_ids(self) -> List[str]:
        return list(self._index.keys())

    def latest_by_label(self, label: str) -> RegistryEntry:
        runs = [e for e in self._index.values() if e.label == label]
        if not runs:
            raise KeyError(f"No registered run for label '{label}'")
        runs.sort(key=lambda e: e.created_at)
        return runs[-1]
