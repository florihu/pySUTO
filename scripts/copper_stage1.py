"""copper_stage1.py
=================
Copper's Stage 1 build order, once, as data (#247). ``STEPS`` lists every step of the
order of ADR 0024, 0027 and 0030 (am.): the script or feed it runs, the artifacts it
reads and writes, the guard that refuses a stale input, and whether the hook runs it or
the maintainer does. The hook :func:`run_stage1` executes the automatic rows;
:func:`render_table` draws the table that ``scripts/README.md`` holds; :func:`drive` is the
one body of the three feed drivers (``baci_feed.py``, ``icsg_feed.py``,
``crude_ore_feed.py``), whose help text comes from their row.

A skipped or reordered step fails by name: :func:`validate` refuses a table in which a step
reads what only a later step writes, and the ``check`` of a manual step refuses a data
directory in which that step has not run. The refusals that live in the builders (#53 stale
trade-share weights, #63 an ICSG input parsed against another BACI version) stay where they
refuse; the row names them.

Public API
----------
Step, StepOrderError, STEPS                       The table
validate, render_table                            Its consistency and its rendering
run_stage1, run_steps, baci_source_version        The hook
drive, driver_description                         The feed drivers' one body
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from copper_feed import ACC_ID, BACI_FEED, CRUDE_ORE_FEED, ICSG_SPEC
from pysuto.config import load_config
from pysuto.feedpipe import FeedSpec, run_feed
from pysuto.logging import get_logger, start_run_log, utf8_stdio_env
from pysuto.registry import stage_lock

_log = get_logger(__name__)

_SCRIPTS_DIR = Path(__file__).resolve().parent


class StepOrderError(ValueError):
    """A Stage 1 step is skipped, or the table puts a step before what it reads."""


@dataclass(frozen=True)
class Step:
    """One row of the table.

    ``how`` is ``"script"`` (the hook runs ``command``'s script as a subprocess with
    ``args(data_dir)``), ``"feed"`` (the hook runs ``spec`` through ``run_feed``) or
    ``"manual"`` (the maintainer runs it; the hook runs its ``check`` first).
    ``reads`` and ``writes`` name artifacts (``input:``, ``feed:``, ``params:``); an artifact
    that no step writes is an external input. ``carries`` are read from the previous
    build, not from an earlier step (the ore-grade loop): they are never ordered.
    """
    name:     str
    how:      str
    command:  str
    reads:    tuple
    writes:   tuple
    carries:  tuple = ()
    guard:    str = ""
    adr:      str = ""
    args:     Optional[Callable[[str], tuple]] = None
    spec:     Optional[FeedSpec] = None
    check:    Optional[Callable[[str], None]] = None


# =============================================================================
# The manual steps' checks
# =============================================================================

def baci_source_version(data_dir: str) -> int:
    """The registered gross BACI version the re-export netting reads (ADR 0027): the one
    the ICSG input of ``data_dir`` was parsed against, as its ``parents.json`` records it
    (``icsg_clean --baci-version N --to-feed``). ``build_baci_reexport`` refuses any
    other (#63), so the hook reads the record instead of pinning a number.

    Raises
    ------
    ValueError
        If the ICSG input records no BACI version.
    """
    path = os.path.join(str(data_dir), "input", "feed", "icsg", "current", "parents.json")
    if not os.path.isfile(path):
        raise ValueError(f"stage 1: {path} is missing — the ICSG input records no BACI "
                         "version; run icsg_clean --baci-version N --to-feed first")
    with open(path, encoding="utf-8") as f:
        version = json.load(f).get("inputs", {}).get("feed", {}).get("baci")
    if version is None:
        raise ValueError(f"stage 1: {path} names no baci version")
    return int(version)


def _check_icsg_clean(data_dir: str) -> None:
    try:
        baci_source_version(data_dir)
    except ValueError as e:
        raise StepOrderError(f"stage 1: step 'icsg_clean' was skipped or stale: {e}") from e


def _check_register_gross_baci(data_dir: str) -> None:
    _check_icsg_clean(data_dir)        # N comes from the ICSG input's record
    version = baci_source_version(data_dir)
    snapshot = os.path.join(str(data_dir), "input", "feed", "baci", f"v{version}")
    if not os.path.isdir(snapshot):
        raise StepOrderError(f"stage 1: step 'register_gross_baci' was skipped: {snapshot} "
                             f"is missing, but the ICSG input was parsed against baci "
                             f"v{version}")


def _reexport_args(data_dir: str) -> tuple:
    return ("--source-version", str(baci_source_version(data_dir)), "--data-dir", data_dir)


def _data_dir_args(data_dir: str) -> tuple:
    return ("--data-dir", data_dir)


# =============================================================================
# The table
# =============================================================================

STEPS = (
    Step("baci_parse", "manual", "scripts/parse/baci_parse/baci_parse_feed.py",
         reads=("raw:baci",), writes=("parse:baci",),
         guard="Writes data/input/feed/baci/v0, which is not a registered gross version yet.",
         adr="ADR 0027"),
    Step("register_gross_baci", "manual", "InputRegistries.initialize",
         reads=("parse:baci",), writes=("input:baci_gross",),
         guard="Copy v0 into current/ with no reexport_ledger.csv; icsg_clean refuses a "
               "netted version.",
         adr="ADR 0027", check=_check_register_gross_baci),
    Step("icsg_clean", "manual", "scripts/parse/icsg_parse/icsg_clean.py --baci-version N "
                                  "--to-feed",
         reads=("input:baci_gross", "raw:icsg"), writes=("input:icsg",),
         guard="Records N in the ICSG input's parents.json (#63).",
         adr="ADR 0030", check=_check_icsg_clean),
    Step("build_baci_reexport", "script", "scripts/build_baci_reexport.py --source-version N",
         reads=("input:baci_gross", "input:icsg"), writes=("input:baci",),
         guard="Refuses an ICSG input parsed against another BACI version than N, or none "
               "(#63).",
         adr="ADR 0027", args=_reexport_args),
    Step("baci_feed", "feed", "scripts/baci_feed.py",
         reads=("input:baci",), writes=("feed:baci",),
         adr="ADR 0027", spec=BACI_FEED),
    Step("build_trade_shares", "script", "scripts/build_trade_shares.py",
         reads=("feed:baci", "input:icsg"), writes=("params:trade_shares",),
         guard="Refuses when the newest BACI feed run was built from an older baci input; "
               "records the BACI feed run in parents.json.",
         adr="ADR 0024", args=_data_dir_args),
    Step("icsg_feed", "feed", "scripts/icsg_feed.py",
         reads=("input:icsg", "params:trade_shares"), writes=("feed:icsg",),
         carries=("params:ore_grade",),
         guard="Refuses trade-share weights whose parents.json names another BACI feed run "
               "or input version (#53).",
         adr="ADR 0024, 0030", spec=ICSG_SPEC),
    Step("crude_ore_feed", "feed", "scripts/crude_ore_feed.py",
         reads=("input:crude_ore",), writes=("feed:crude_ore",),
         adr="ADR 0024", spec=CRUDE_ORE_FEED),
    Step("build_ore_grade", "manual", "scripts/build_ore_grade.py",
         reads=("feed:icsg", "feed:crude_ore"), writes=("params:ore_grade",),
         guard="Records its parents in parents.json; no guard refuses a stale grade, so "
               "rebuild it, then icsg_feed, after a feed change.",
         adr="ADR 0023"),
)


def validate(steps) -> None:
    """Raise :class:`StepOrderError` unless every step name is unique and no step reads an
    artifact that only a *later* step writes."""
    seen, writer = set(), {}
    for i, s in enumerate(steps):
        if s.name in seen:
            raise StepOrderError(f"stage 1: step '{s.name}' is in the table twice")
        seen.add(s.name)
        for a in s.writes:
            writer.setdefault(a, i)
    for i, s in enumerate(steps):
        for a in s.reads:
            if a in writer and writer[a] >= i:
                later = steps[writer[a]].name
                raise StepOrderError(f"stage 1: step '{s.name}' reads '{a}', which only the "
                                     f"later step '{later}' writes — the order is wrong")


# =============================================================================
# The hook
# =============================================================================

def _run_script(script: str, *args: str, data_dir: str) -> None:
    """Run ``scripts/<script>`` as a subprocess from the working directory, its output
    appended to ``<data_dir>/logs/<script>.log``; raise ``RuntimeError`` with its tail
    if it fails."""
    cmd = [sys.executable, str(_SCRIPTS_DIR / script), *args]
    os.makedirs(os.path.join(data_dir, "logs"), exist_ok=True)
    log_path = os.path.join(data_dir, "logs", f"{Path(script).stem}.log")
    _log.info("stage 1: %s", " ".join(cmd[1:]))
    with open(log_path, "a", encoding="utf-8") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                            env=utf8_stdio_env()).returncode
    if rc != 0:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            tail = "".join(f.readlines()[-30:])
        raise RuntimeError(f"stage 1: {script} exited {rc} (log {log_path}):\n{tail}")


def run_steps(steps, data_dir: str) -> "dict[str, str]":
    """Validate *steps*, check the manual ones, then run the automatic ones in order.

    Nothing runs before every check has passed. Returns ``{feed_id: feed_run_id}`` for the
    feed steps.
    """
    data_dir = str(data_dir)
    validate(steps)
    for s in steps:
        if s.how == "manual" and s.check is not None:
            s.check(data_dir)
    run_ids = {}
    for s in steps:
        if s.how == "script":
            _run_script(Path(s.command.split()[0]).name, *s.args(data_dir),
                        data_dir=data_dir)
        elif s.how == "feed":
            run_log = os.path.join(data_dir, "logs",
                                   f"{s.spec.feed_id}_{datetime.now():%Y%m%d_%H%M%S}.log")
            run_ids[s.spec.feed_id] = run_feed(s.spec, acc_id=ACC_ID, data_dir=data_dir,
                                               run_log=run_log).run_id
    return run_ids


def run_stage1(data_dir: str) -> "dict[str, str]":
    """Copper's Stage 1: the automatic rows of ``STEPS`` in table order, from the
    *registered* inputs of ``data_dir`` (ADR 0024, 0027, 0030).

    The manual rows (BACI parse, gross registration, ``icsg_clean --to-feed``,
    ``build_ore_grade``) read ``data/input/raw`` or the finished feed runs and stay by hand;
    their checks run first. ``build_ore_grade`` is not run here: the ICSG feed reads its
    params, so rerunning it would make them stale against the run. A byte-identical rebuild
    bumps no input version: the registries version a ``current/`` by its sha256 only. The
    one input that does change is ``trade_shares``, whose ``parents.json`` names the BACI
    feed run, so every run of this hook registers a new ``trade_shares`` version.

    The caller holds the stage lock (the pipeline's ``feed`` step does), so the steps run
    one at a time. The ``build_*`` scripts run as subprocesses (their ``main`` takes no
    lock) and the feeds in-process through ``run_feed`` (no lock either); the feed
    drivers' own ``__main__`` locks would refuse while the caller holds it.

    Returns
    -------
    dict
        ``{feed_id: feed_run_id}`` for ``baci``, ``icsg`` and ``crude_ore``.
    """
    return run_steps(STEPS, data_dir)


# =============================================================================
# Rendering and the feed drivers
# =============================================================================

def render_table(steps) -> str:
    """The table as markdown: one row per step, in order, with how it runs and its guard."""
    rows = ["| # | Step | Run by | Command | Reads | Writes | Guard |",
            "|---|---|---|---|---|---|---|"]
    for i, s in enumerate(steps, 1):
        by = "hook" if s.how != "manual" else "hand"
        reads = ", ".join(s.reads + tuple(f"{a} (previous build)" for a in s.carries))
        rows.append(f"| {i} | {s.name} | {by} | `{s.command}` | {reads} | "
                    f"{', '.join(s.writes)} | {s.guard} |")
    return "\n".join(rows)


def _step_of(spec: FeedSpec) -> Step:
    for s in STEPS:
        if s.spec is spec:
            return s
    raise StepOrderError(f"stage 1: no step of the table builds the feed '{spec.feed_id}'")


def driver_description(step: Step) -> str:
    """The ``--help`` text of the driver of a feed step, drawn from its row."""
    pos = [s.name for s in STEPS].index(step.name) + 1
    guard = f" Guard: {step.guard}" if step.guard else ""
    before = [s.name for s in STEPS[:pos - 1] if set(s.writes) & set(step.reads)]
    after = f", after {', '.join(before)}" if before else ""
    return (f"Build the {step.spec.feed_id} feed (one feed run in data/proc/feed/registry/): "
            f"step {pos} of {len(STEPS)} of the Stage 1 build order ({step.adr}){after}."
            f"{guard} The table is STEPS in "
            "scripts/copper_stage1.py. Reads config/config.yaml relative to the working "
            "directory, so run it from the repo root; takes no other options.")


def drive(spec: FeedSpec) -> None:
    """The body of a feed driver: parse the command line (none but ``--help``), take the
    stage lock named after the step (registries have no locking, #101), start the run log
    and build the feed. ``--help`` builds and writes nothing."""
    step = _step_of(spec)
    argparse.ArgumentParser(description=driver_description(step)).parse_args()
    with stage_lock(step.name):
        start_run_log("data", spec.feed_id)
        run_feed(spec, acc_id=load_config("config/config.yaml").pipeline.acc_id)
