"""prune_runs.py
=============
Delete the run directories it is given and prune them from their stage registries.

    python tools/prune_runs.py --data-dir data const_20261201_102314_191dfb3b ...
    python tools/prune_runs.py --data-dir data --yes const_20261201_102314_191dfb3b ...

It deletes only the run ids named on the command line, and only with ``--yes``; without
it, it prints what it would delete and the stored runs that name each one as a parent.
Every id must be a run directory of ``imp``, ``const``, ``opt``, ``uncprop`` or ``psut``
under ``<data-dir>/proc``, or the call deletes nothing. The deletion holds the stage
lock, since the registries have no locking of their own. Which runs may go is the
maintainer's call (CLAUDE.md "Data, registries & artefacts").
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil

from pysuto.registry import stage_lock

STAGES = ("imp", "const", "opt", "uncprop", "psut")
RUN_ID = re.compile(r"^(%s)_\d{8}_\d{6}_[0-9a-f]{8}$" % "|".join(STAGES))


def _size_gb(path: str) -> float:
    return sum(os.path.getsize(os.path.join(d, f))
               for d, _, fs in os.walk(path) for f in fs) / 1e9


def _children(proc: str, run_id: str) -> list:
    """The stored runs whose ``parents.upstream`` names ``run_id``."""
    out = []
    for path in glob.glob(os.path.join(proc, "*", "*", "metadata.json")):
        try:
            with open(path, encoding="utf-8") as fh:
                upstream = json.load(fh).get("parents", {}).get("upstream", {})
        except (OSError, ValueError):
            continue
        if run_id in upstream.values():
            out.append(os.path.basename(os.path.dirname(path)))
    return sorted(out)


def _unregister(proc: str, stage: str, run_id: str) -> None:
    path = os.path.join(proc, stage, "registry.json")
    with open(path, encoding="utf-8") as fh:
        reg = json.load(fh)
    runs = reg["runs"] if isinstance(reg.get("runs"), dict) else reg
    runs.pop(run_id, None)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(reg, fh, indent=2)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Delete the named run directories and their registry entries; "
                    "without --yes, only list them.")
    parser.add_argument("run_ids", nargs="+", metavar="RUN_ID",
                        help="imp_, const_, opt_, uncprop_ or psut_ run ids to delete.")
    parser.add_argument("--data-dir", required=True,
                        help="Data root holding proc/ (copper: data).")
    parser.add_argument("--yes", action="store_true",
                        help="Delete; without it nothing is deleted.")
    args = parser.parse_args(argv)
    proc = os.path.join(args.data_dir, "proc")

    targets = []
    for run_id in dict.fromkeys(args.run_ids):
        match = RUN_ID.match(run_id)
        if match is None:
            parser.error(f"{run_id!r} is no run id of {', '.join(STAGES)}")
        run_dir = os.path.join(proc, match.group(1), run_id)
        if not os.path.isdir(run_dir):
            parser.error(f"{run_dir} is no run directory")
        targets.append((match.group(1), run_id, run_dir))

    for stage, run_id, run_dir in targets:
        children = _children(proc, run_id)
        print(f"{run_id}  {_size_gb(run_dir):.2f} GB"
              + (f"  (parent of {', '.join(children)})" if children else ""))
    print(f"{len(targets)} runs, {sum(_size_gb(d) for _, _, d in targets):.2f} GB")
    if not args.yes:
        print("nothing deleted: add --yes to delete these runs")
        return
    with stage_lock("prune_runs", root=proc):
        for stage, run_id, run_dir in targets:
            shutil.rmtree(run_dir)
            _unregister(proc, stage, run_id)
    print(f"deleted {len(targets)} runs and their registry entries")


if __name__ == "__main__":
    main()
