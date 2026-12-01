"""run_context.py
================
The run context of the Stage 1 builders (#248).

``BuilderRun`` owns what ``build_trade_shares``, ``build_baci_reexport``,
``build_ore_grade`` and ``icsg_clean`` shared: the paths of one data dir, the read-only
and the registering view of the input registries, the stage lock, the newest feed run, the
#53 guard and the ``parents.json`` write. A builder holds no module-global path, so a test
passes a ``tmp_path``. The builders print their report to stdout, which the Stage 1 hook
captures as their log (``copper_stage1._run_script``).
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from pysuto.input_registry import PARAMS_PARENTS, InputRegistries
from pysuto.registry import stage_lock


class BuilderRun:
    """One data dir's paths, registry views, lock and parents write for a builder.

    Parameters
    ----------
    data_dir : the data root holding ``input/`` and ``proc/`` (default ``data``).
    """

    def __init__(self, data_dir: str = "data") -> None:
        self.data_dir      = str(data_dir)
        self.input_root    = os.path.join(self.data_dir, "input")
        self.proc_root     = os.path.join(self.data_dir, "proc")
        self.acc_dir       = os.path.join(self.proc_root, "acc")
        self.feed_registry = os.path.join(self.proc_root, "feed", "registry")

    def current_dir(self, kind: str, id_: str) -> str:
        """``<input_root>/<kind>/<id_>/current``, the directory a builder writes."""
        return os.path.join(self.input_root, kind, id_, "current")

    def register(self) -> InputRegistries:
        """Version every edited ``current/``: a build step's call, never a lookup's."""
        return InputRegistries.initialize(root=self.input_root)

    def inputs(self) -> InputRegistries:
        """The registries read-only: a lookup never versions a ``current/`` (#93)."""
        return InputRegistries.load(root=self.input_root)

    def lock(self, driver: str):
        """The stage lock of ``proc_root``: registries have no locking of their own."""
        return stage_lock(driver, root=self.proc_root)

    def latest_feed_run(self, label: str) -> str:
        """The newest ``feed_<label>_*`` run directory under the feed registry."""
        return latest_feed_run(self.feed_registry, label)

    def feed_froot(self, label: str) -> "tuple[str, np.ndarray]":
        """``(run id, F_root)`` of the newest ``feed_<label>_*`` run; prints the run."""
        run = self.latest_feed_run(label)
        print(f"   {label:10s} ← {os.path.basename(run)}")
        return os.path.basename(run), np.load(os.path.join(run, "result.npz"))["F_root"]

    def check_feed_current(self, feed_id: str) -> None:
        """Raise unless the newest ``feed_id`` feed run was built from that input in force.

        A parents record that names the run alone would stay consistent with a run that
        read an older matrix when the input was registered after it ran (#53's class).
        """
        run = self.latest_feed_run(feed_id)
        with open(os.path.join(run, "metadata.json"), encoding="utf-8") as f:
            built = json.load(f)["parents"]["inputs"]["feed"]["version"]
        now = self.inputs().feed.entry(feed_id)["version"]
        if built != now:
            raise ValueError(f"{os.path.basename(run)} was built from {feed_id} v{built}, "
                             f"but v{now} is in force — rerun {feed_id}_feed first")

    def write_parents(self, out_dir: str, record: dict, name: str = PARAMS_PARENTS) -> dict:
        """Write ``record`` as ``name`` (``parents.json``) in ``out_dir``, where the params
        registry hashes it, so a rebuild from other parents is a new version; return it."""
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, sort_keys=True)
        return record


def latest_feed_run(registry_dir: str, label: str) -> str:
    """The newest ``feed_<label>_*`` run directory under ``registry_dir``."""
    dirs = sorted(glob.glob(os.path.join(registry_dir, f"feed_{label}_*")))
    if not dirs:
        raise FileNotFoundError(f"no feed_{label}_* run under {registry_dir}")
    return dirs[-1]
