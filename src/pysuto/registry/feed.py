"""
feed.py
=======
``DataFeedRegistry`` — Stage-1 output registry.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from pysuto.meta import DataFeedMetadata

from pysuto._provenance import now_iso
from ._sidecar import (
    RegistryEntry,
    build_sidecar,
    make_run_id,
)
from .base import BaseOutputRegistry


_PROPAGATION_KEYS = ("cv_total", "F_root_sum", "sigma_root_mean")


def propagation_summary(sidecar: dict) -> dict:
    """Read the propagation summary of a feed run from its sidecar.

    A run registered with a result carries it in ``stage_summary["propagation"]``.
    A run of the earlier layout carries the same three values in ``feed_metadata``;
    the function reads those when the block is absent.

    Parameters
    ----------
    sidecar : dict
        The run's ``metadata.json`` content.

    Returns
    -------
    dict
        ``cv_total``, ``F_root_sum`` and ``sigma_root_mean``; a value is None when
        the run was registered without a result.
    """
    block = (sidecar.get("stage_summary") or {}).get("propagation")
    if block is None:
        block = sidecar.get("feed_metadata") or {}
    return {k: block.get(k) for k in _PROPAGATION_KEYS}


class DataFeedRegistry(BaseOutputRegistry):
    """Stage-1 registry.

    Per-run directory layout::

        data/proc/feed/registry/
        ├── registry.json
        └── feed_<id>_<ts>_<code>/
            ├── metadata.json         ← harmonized sidecar (+ ``feed_metadata`` block)
            ├── feed.pkl              ← WeightMatrix + concordance pickle
            ├── result.npz            ← F_root, sigma_root, cv_root, cv_src
            ├── F_src.npy             ← (optional) source flow vector
            └── diag/<run_id>_feed.png

    The sidecar's ``parents.inputs.feed.id`` carries the upstream
    input-feed-id (e.g. ``"feed_a"``); :meth:`latest_by_input_feed_id`
    follows that link to look a run up by its input feed id.

    Parameters
    ----------
    odir : str, default "data/proc/feed/registry"
        The storage directory.
    """

    STAGE = "feed"

    def __init__(self, odir: str = "data/proc/feed/registry") -> None:
        super().__init__(storage_dir=odir)
        self._input_feed_idx: dict[str, list[str]] = {}  # input_feed_id -> [run_ids]

    # ── overridden lifecycle: rebuild reverse index ───────────────────

    def load_index(self) -> None:
        """Load the index and rebuild the index by input feed id.
        """
        super().load_index()
        self._rebuild_input_feed_index()

    def _rebuild_input_feed_index(self) -> None:
        self._input_feed_idx.clear()
        for run_id, entry in self._index.items():
            try:
                sidecar = self._read_sidecar(run_id)
            except (FileNotFoundError, json.JSONDecodeError) as exc:
                warnings.warn(f"Feed run '{run_id}' has no readable sidecar and is left "
                              f"out of the input-feed index: {exc}")
                continue
            feed_ref = (sidecar.get("parents", {})
                              .get("inputs", {})
                              .get("feed"))
            if not feed_ref:
                continue
            fid = feed_ref.get("id")
            if not fid:
                continue
            self._input_feed_idx.setdefault(fid, []).append(run_id)
        # Sort each bucket by created_at ascending so [-1] = latest.
        for fid, run_ids in self._input_feed_idx.items():
            run_ids.sort(key=lambda r: self._index[r].created_at)

    # ── register ──────────────────────────────────────────────────────

    def register(
        self,
        feed: Any,
        metadata: DataFeedMetadata,
        *,
        parents:       dict,
        result:        Any = None,
        F_src:         Optional[np.ndarray] = None,
        label:         Optional[str] = None,
        stage_config:  Optional[dict] = None,
        stage_summary: Optional[dict] = None,
    ) -> RegistryEntry:
        """Persist a Stage-1 run and append it to the index.

        The method does not save the index: call ``save`` after a batch of
        registrations.

        Parameters
        ----------
        feed : object
            Any object with a ``save(path=...)`` method.
        metadata : DataFeedMetadata
            The feed's metadata, stored in the sidecar's ``feed_metadata`` block.
        parents : dict
            Required. ``{"inputs": {"acc": {"id": ..., "version": ...},
            "feed": {"id": ..., "version": ...}}, "upstream": {}}``.
        result : object, optional
            The propagation result; its arrays go to ``result.npz``.
        F_src : numpy.ndarray, optional
            The source flow vector, saved as ``F_src.npy``.
        label : str, optional
            The human label; ``metadata.feed_name`` when omitted.
        stage_config : dict, optional
            Settings for the sidecar.
        stage_summary : dict, optional
            Summary for the sidecar. When ``result`` is given, its ``propagation`` key
            holds ``cv_total``, ``F_root_sum`` and ``sigma_root_mean`` of the result.

        Returns
        -------
        RegistryEntry
            The index entry of the new run.

        Raises
        ------
        ValueError
            If ``parents`` has no ``inputs`` block.
        """
        if "inputs" not in parents:
            raise ValueError("parents must contain an 'inputs' block")

        _fid = (parents.get("inputs", {}).get("feed", {}).get("id") or
                getattr(metadata, "feed_name", "") or "")
        run_id = make_run_id(f"feed_{_fid}") if _fid else self._new_run_id()
        created_at = now_iso()
        if label is None:
            label = getattr(metadata, "feed_name", "") or ""

        run_dir = self._make_run_dir(run_id)
        Path(os.path.join(run_dir, "diag")).mkdir(parents=True, exist_ok=True)

        if result is not None:
            stage_summary = dict(stage_summary or {})
            stage_summary["propagation"] = {
                "cv_total":        float(result.cv_src),
                "F_root_sum":      float(np.nansum(result.F_root)),
                "sigma_root_mean": float(np.nanmean(result.sigma_root)),
            }

        feed.save(path=os.path.join(run_dir, "feed.pkl"))

        if result is not None:
            arrays = dict(
                F_root     = result.F_root,
                sigma_root = result.sigma_root,
                cv_root    = result.cv_root,
                cv_src     = np.array([result.cv_src]),
            )
            row_pen = getattr(result, "row_penalized", None)
            if row_pen is not None:
                arrays["row_penalized"] = np.asarray(row_pen, dtype=bool)
            obs_zero = getattr(result, "observed_zero", None)
            if obs_zero is not None:
                arrays["observed_zero"] = np.asarray(obs_zero, dtype=bool)
            np.savez(os.path.join(run_dir, "result.npz"), **arrays)

        if F_src is not None:
            np.save(os.path.join(run_dir, "F_src.npy"),
                    np.asarray(F_src, dtype=float))

        sidecar = build_sidecar(
            run_id        = run_id,
            stage         = self.STAGE,
            label         = label,
            created_at    = created_at,
            parents       = parents,
            stage_config  = stage_config,
            stage_summary = stage_summary,
            extra         = {"feed_metadata": metadata.to_dict()},
        )
        self._write_sidecar(run_dir, sidecar)

        entry = self._add_entry(run_id=run_id, label=label, created_at=created_at)

        feed_ref = parents.get("inputs", {}).get("feed")
        if feed_ref and feed_ref.get("id"):
            self._input_feed_idx.setdefault(feed_ref["id"], []).append(run_id)

        return entry

    # ── lookup ────────────────────────────────────────────────────────

    def latest_by_input_feed_id(self, input_feed_id: str) -> RegistryEntry:
        """Return the latest run whose ``parents.inputs.feed.id`` matches an id.

        Parameters
        ----------
        input_feed_id : str
            The input feed id.

        Returns
        -------
        RegistryEntry
            The most recently created matching run.

        Raises
        ------
        KeyError
            If no registered run has this input feed id.
        """
        run_ids = self._input_feed_idx.get(input_feed_id, [])
        if not run_ids:
            raise KeyError(f"No registered run for input feed_id '{input_feed_id}'. "
                           f"Known input feed_ids: {self.input_feed_ids()}")
        return self._index[run_ids[-1]]

    def input_feed_ids(self) -> List[str]:
        """Return the distinct input feed ids that registered runs reference.

        Returns
        -------
        list of str
            The ids, sorted.
        """
        return sorted(self._input_feed_idx.keys())

    def __contains__(self, key: str) -> bool:
        if key in self._index:
            return True
        return key in self._input_feed_idx

    def resolve(self, key: str) -> RegistryEntry:
        """Resolve a run id, or an input feed id to its latest run.

        Parameters
        ----------
        key : str
            A run id or an input feed id.

        Returns
        -------
        RegistryEntry
            The run.

        Raises
        ------
        KeyError
            If the key is neither a run id nor an input feed id.
        """
        if key in self._index:
            return self._index[key]
        return self.latest_by_input_feed_id(key)

    # ── lazy loaders ──────────────────────────────────────────────────

    def load_metadata(self, key: str) -> DataFeedMetadata:
        """Return the feed metadata of a run.

        Parameters
        ----------
        key : str
            A run id or an input feed id.

        Returns
        -------
        DataFeedMetadata
            The metadata block of the run's sidecar.

        Raises
        ------
        KeyError
            If the sidecar has no ``feed_metadata`` block.
        """
        entry = self.resolve(key)
        sidecar = self._read_sidecar(entry.run_id)
        feed_meta_dict = sidecar.get("feed_metadata")
        if feed_meta_dict is None:
            raise KeyError(
                f"sidecar for {entry.run_id} has no 'feed_metadata' block"
            )
        return DataFeedMetadata.from_dict(feed_meta_dict)

    def load_sidecar(self, key: str) -> dict:
        """Return the sidecar of a run.

        Parameters
        ----------
        key : str
            A run id or an input feed id.

        Returns
        -------
        dict
            The run's ``metadata.json``.
        """
        entry = self.resolve(key)
        return self._read_sidecar(entry.run_id)

    def load_result(self, key: str) -> Dict[str, np.ndarray]:
        """Return the arrays of a run's ``result.npz``.

        Parameters
        ----------
        key : str
            A run id or an input feed id.

        Returns
        -------
        dict
            The array of each name in the file.

        Raises
        ------
        FileNotFoundError
            If the run has no ``result.npz``.
        """
        entry = self.resolve(key)
        npz_path = os.path.join(entry.run_dir, "result.npz")
        if not os.path.exists(npz_path):
            raise FileNotFoundError(
                f"No result.npz found for feed run '{entry.run_id}'. "
                "Was a PropagationResult passed to register()?"
            )
        z = np.load(npz_path)
        return {k: z[k] for k in z.files}

    def load_feed(self, key: str, feed_cls: Any, acc_struct: Any) -> Any:
        """Load the feed object of a run.

        Parameters
        ----------
        key : str
            A run id or an input feed id.
        feed_cls : type
            The feed class; its ``load`` reads the pickle.
        acc_struct : pysuto.acc.AccountingStructure
            The accounting structure of the feed.

        Returns
        -------
        object
            The feed that ``feed_cls.load`` returns.
        """
        entry = self.resolve(key)
        pkl = os.path.join(entry.run_dir, "feed.pkl")
        sidecar = self._read_sidecar(entry.run_id)
        feed_id = (sidecar.get("parents", {})
                          .get("inputs", {})
                          .get("feed", {})
                          .get("id"))
        return feed_cls.load(feed_id, acc_struct, path=pkl)

    # ── summary ───────────────────────────────────────────────────────

    def summary_df(self) -> pd.DataFrame:
        """Summarise the registered runs, one row per run.

        Returns
        -------
        pandas.DataFrame
            The index fields joined with the sidecar's feed fields, indexed by
            ``run_id``. A run with an unreadable sidecar keeps its index fields only.
        """
        if not self._index:
            return pd.DataFrame(columns=["run_id"]).set_index("run_id")

        rows = []
        for run_id, entry in self._index.items():
            row: dict[str, Any] = entry.to_index_dict()
            try:
                sidecar = self._read_sidecar(run_id)
                meta = DataFeedMetadata.from_dict(sidecar.get("feed_metadata", {}))
                prop = propagation_summary(sidecar)
                row.update({
                    "input_feed_id":   (sidecar.get("parents", {})
                                                .get("inputs", {})
                                                .get("feed", {})
                                                .get("id")),
                    "input_acc_id":    (sidecar.get("parents", {})
                                                .get("inputs", {})
                                                .get("acc", {})
                                                .get("id")),
                    "feed_name":       meta.feed_name,
                    "iedc_type":       meta.iedc_type,
                    "cv_total_%":      round(prop["cv_total"] * 100, 3)
                                       if prop["cv_total"] is not None else None,
                    "F_root_sum":      prop["F_root_sum"],
                    "sigma_root_mean": prop["sigma_root_mean"],
                    "person":          meta.person,
                    "dataset_link":    meta.dataset_link,
                })
            except Exception as exc:
                warnings.warn(f"Could not load sidecar for '{run_id}': {exc}")
            rows.append(row)
        return pd.DataFrame(rows).set_index("run_id")
