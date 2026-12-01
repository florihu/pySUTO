"""copper_stage1.py
=================
Copper's Stage 1 build order, once, as data. ``STEPS`` lists every step of the order of
ADR 0024, 0027 and 0030 (am.): the script or feed it runs, the artifacts it reads and
writes, the guard that refuses a stale input, and whether the hook runs it or the
maintainer does. The hook :func:`run_stage1` executes the automatic rows;
:func:`render_table` draws the table that ``scripts/README.md`` holds; :func:`drive` is
the one body of the three feed drivers (``baci_feed.py``, ``icsg_feed.py``,
``crude_ore_feed.py``), whose help text comes from their row.

A skipped or reordered step fails by name: :func:`validate` refuses a table in which a
step reads what only a later step writes, or reads an artifact the table does not
declare, and the ``check`` of a manual step refuses a data directory in which that step
has not run. The refusals that live in the builders (stale trade-share weights, an ICSG
input parsed against another BACI version) stay where they refuse; the row names them.

Public API
----------
Kind, Step, StepOrderError, STEPS, EXTERNAL       The table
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
from enum import Enum
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from copper_feed import BACI_FEED, CRUDE_ORE_FEED, ICSG_SPEC
from copper_labels import ACC_ID
from pysuto.config import load_config
from pysuto.feedpipe import FeedSpec, run_feed
from pysuto.logging import get_logger, start_run_log, utf8_stdio_env
from pysuto.registry import stage_lock

_log = get_logger(__name__)

_SCRIPTS_DIR = Path(__file__).resolve().parent


class StepOrderError(ValueError):
    """A Stage 1 step is skipped, or the table puts a step before what it reads."""


class Kind(Enum):
    """How a step runs: ``SCRIPT`` is a subprocess of the hook, ``FEED`` an in-process
    ``run_feed`` and ``MANUAL`` a step the maintainer runs."""
    SCRIPT = "script"
    FEED   = "feed"
    MANUAL = "manual"


@dataclass(frozen=True)
class Step:
    """One row of the table.

    ``how`` says how the step runs. A ``SCRIPT`` step names its file in ``script``
    (under ``scripts/``) and builds its arguments with ``args(data_dir)``; a ``FEED`` step
    holds its ``spec``; a ``MANUAL`` step may hold a ``check(data_dir)`` that the hook
    runs first. ``command`` is the command line the docs show. ``reads`` and ``writes``
    name artifacts (``input:``, ``feed:``, ``params:``); ``carries`` are read from the
    previous build, not from an earlier step (the ore-grade loop), so they are never
    ordered.
    """
    name:     str
    how:      Kind
    command:  str
    reads:    tuple
    writes:   tuple
    carries:  tuple = ()
    guard:    str = ""
    adr:      str = ""
    script:   str = ""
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
    other (ADR 0030 am.), so the hook reads the record instead of pinning a number.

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


def _recorded_version(data_dir: str) -> int:
    """``baci_source_version``, its refusal named for the step that writes the record."""
    try:
        return baci_source_version(data_dir)
    except ValueError as e:
        raise StepOrderError(
            f"stage 1: step 'icsg_clean' was skipped or stale: {e}") from e


def _check_icsg_clean(data_dir: str) -> None:
    _recorded_version(data_dir)


def _check_register_gross_baci(data_dir: str) -> None:
    version = _recorded_version(data_dir)
    snapshot = os.path.join(str(data_dir), "input", "feed", "baci", f"v{version}")
    if not os.path.isdir(snapshot):
        raise StepOrderError(
            f"stage 1: step 'register_gross_baci' was skipped: {snapshot} is missing, "
            f"but the ICSG input was parsed against baci v{version}")


def _reexport_args(data_dir: str) -> tuple:
    version = baci_source_version(data_dir)
    return ("--source-version", str(version), "--data-dir", data_dir)


def _data_dir_args(data_dir: str) -> tuple:
    return ("--data-dir", data_dir)


# =============================================================================
# The table
# =============================================================================

# Artifacts no step writes: the raw sources and the registered crude-ore input.
EXTERNAL = ("raw:baci", "raw:icsg", "input:crude_ore")

STEPS = (
    Step("baci_parse", Kind.MANUAL, "scripts/parse/baci_parse/baci_parse_feed.py",
         reads=("raw:baci",), writes=("parse:baci",), adr="ADR 0027"),
    Step("register_gross_baci", Kind.MANUAL, "InputRegistries.initialize",
         reads=("parse:baci",), writes=("input:baci_gross",),
         guard="Set aside current/reexport_*.csv, copy v0/{values,quantity_recon,"
               "quantity_cv_scale}.csv into current/, register; icsg_clean refuses a "
               "netted version.",
         adr="ADR 0027", check=_check_register_gross_baci),
    Step("icsg_clean", Kind.MANUAL,
         "scripts/parse/icsg_parse/icsg_clean.py --baci-version N --to-feed",
         reads=("input:baci_gross", "raw:icsg"), writes=("input:icsg",),
         guard="Records N in the ICSG input's parents.json.",
         adr="ADR 0030 am.", check=_check_icsg_clean),
    Step("build_baci_reexport", Kind.SCRIPT,
         "scripts/build_baci_reexport.py --source-version N",
         reads=("input:baci_gross", "input:icsg"), writes=("input:baci",),
         guard="Refuses an ICSG input parsed against another BACI version than N, or "
               "none.",
         adr="ADR 0027, 0030 am.", script="build_baci_reexport.py", args=_reexport_args),
    Step("baci_feed", Kind.FEED, "scripts/baci_feed.py",
         reads=("input:baci",), writes=("feed:baci",), adr="ADR 0027", spec=BACI_FEED),
    Step("build_trade_shares", Kind.SCRIPT, "scripts/build_trade_shares.py",
         reads=("feed:baci", "input:icsg"), writes=("params:trade_shares",),
         guard="Refuses when the newest BACI feed run was built from an older baci "
               "input; records the BACI feed run in parents.json.",
         adr="ADR 0024", script="build_trade_shares.py", args=_data_dir_args),
    Step("icsg_feed", Kind.FEED, "scripts/icsg_feed.py",
         reads=("input:icsg", "params:trade_shares"), writes=("feed:icsg",),
         carries=("params:ore_grade",),
         guard="Refuses trade-share weights whose parents.json names another BACI feed "
               "run or input version.",
         adr="ADR 0024, 0030 am.", spec=ICSG_SPEC),
    Step("crude_ore_feed", Kind.FEED, "scripts/crude_ore_feed.py",
         reads=("input:crude_ore",), writes=("feed:crude_ore",), adr="ADR 0024",
         spec=CRUDE_ORE_FEED),
    Step("build_ore_grade", Kind.MANUAL, "scripts/build_ore_grade.py",
         reads=("feed:icsg", "feed:crude_ore"), writes=("params:ore_grade",),
         guard="Records its parents in parents.json; no guard refuses a stale grade, so "
               "rebuild it, then icsg_feed, after a feed change.",
         adr="ADR 0023"),
)


def _fit(step: Step) -> None:
    """Raise unless the fields of *step* fit its kind."""
    need = {Kind.SCRIPT: ("script", "args"), Kind.FEED: ("spec",), Kind.MANUAL: ()}
    other = {Kind.SCRIPT: ("spec", "check"), Kind.FEED: ("script", "args", "check"),
             Kind.MANUAL: ("script", "args", "spec")}
    if not isinstance(step.how, Kind):
        raise StepOrderError(f"stage 1: step '{step.name}' has no kind: {step.how!r}")
    for f in need[step.how]:
        if not getattr(step, f):
            raise StepOrderError(
                f"stage 1: {step.how.value} step '{step.name}' has no {f}")
    for f in other[step.how]:
        if getattr(step, f):
            raise StepOrderError(f"stage 1: {step.how.value} step '{step.name}' must not "
                                 f"have {f}")


def validate(steps, external=EXTERNAL) -> None:
    """Raise :class:`StepOrderError` unless every step name is unique, the fields of each
    step fit its kind, no step reads an artifact that only a *later* step writes, and
    every artifact read is written by a step or declared in *external*."""
    seen, writer = set(), {}
    for i, s in enumerate(steps):
        if s.name in seen:
            raise StepOrderError(f"stage 1: step '{s.name}' is in the table twice")
        seen.add(s.name)
        _fit(s)
        for a in s.writes:
            writer.setdefault(a, i)
    for i, s in enumerate(steps):
        for a in s.reads:
            if a in writer and writer[a] >= i:
                later = steps[writer[a]].name
                raise StepOrderError(f"stage 1: step '{s.name}' reads '{a}', which only "
                                     f"the later step '{later}' writes — the order is "
                                     "wrong")
            if a not in writer and a not in external:
                raise StepOrderError(f"stage 1: step '{s.name}' reads '{a}', which no "
                                     "step writes and the table does not declare as "
                                     "external — a typo?")
        for a in s.carries:
            if a not in writer:
                raise StepOrderError(f"stage 1: step '{s.name}' carries '{a}', which no "
                                     "step writes")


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


def run_steps(steps, data_dir: str, external=EXTERNAL) -> "dict[str, str]":
    """Validate *steps*, check the manual ones, then run the automatic ones in order.

    Nothing runs before every check has passed. Returns ``{feed_id: feed_run_id}`` for
    the feed steps.
    """
    data_dir = str(data_dir)
    validate(steps, external)
    for s in steps:
        if s.how is Kind.MANUAL and s.check is not None:
            s.check(data_dir)
    run_ids = {}
    for s in steps:
        if s.how is Kind.SCRIPT:
            _run_script(s.script, *s.args(data_dir), data_dir=data_dir)
        elif s.how is Kind.FEED:
            stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
            run_log = os.path.join(data_dir, "logs", f"{s.spec.feed_id}_{stamp}.log")
            run_ids[s.spec.feed_id] = run_feed(s.spec, acc_id=ACC_ID, data_dir=data_dir,
                                               run_log=run_log).run_id
    return run_ids


def run_stage1(data_dir: str) -> "dict[str, str]":
    """Copper's Stage 1: the automatic rows of ``STEPS`` in table order, from the
    *registered* inputs of ``data_dir`` (ADR 0024, 0027, 0030).

    The manual rows (BACI parse, gross registration, ``icsg_clean --to-feed``,
    ``build_ore_grade``) read ``data/input/raw`` or the finished feed runs and stay by
    hand; their checks run first. ``build_ore_grade`` is not run here: the ICSG feed
    reads its params, so rerunning it would make them stale against the run. A
    byte-identical rebuild bumps no input version: the registries version a ``current/``
    by its sha256 only. The one input that does change is ``trade_shares``, whose
    ``parents.json`` names the BACI feed run, so every run of this hook registers a new
    ``trade_shares`` version.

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
    """The table as markdown: one row per step, in order, with how it runs and its
    guard. An artifact that a step carries into its next build is marked on the step
    that writes it and on the step that carries it."""
    carried = {a: s.name for s in steps for a in s.carries}
    rows = ["| # | Step | Run by | Command | Reads | Writes | Guard |",
            "|---|---|---|---|---|---|---|"]
    for i, s in enumerate(steps, 1):
        by = "hand" if s.how is Kind.MANUAL else "hook"
        reads = ", ".join(s.reads + tuple(f"{a} (previous build)" for a in s.carries))
        writes = ", ".join(f"{a} (read by {carried[a]} on its next build)"
                           if a in carried else a for a in s.writes)
        rows.append(f"| {i} | {s.name} | {by} | `{s.command}` | {reads} | {writes} | "
                    f"{s.guard} |")
    return "\n".join(rows)


def _step_of(spec: FeedSpec) -> Step:
    for s in STEPS:
        if s.spec is spec:
            return s
    raise StepOrderError(
        f"stage 1: no step of the table builds the feed '{spec.feed_id}'")


def driver_description(step: Step) -> str:
    """The ``--help`` text of the driver of a feed step, drawn from its row."""
    pos = [s.name for s in STEPS].index(step.name) + 1
    guard = f" Guard: {step.guard}" if step.guard else ""
    before = [s.name for s in STEPS[:pos - 1] if set(s.writes) & set(step.reads)]
    after = f", after {', '.join(before)}" if before else ""
    return (f"Build the {step.spec.feed_id} feed (one feed run in "
            f"data/proc/feed/registry/): step {pos} of {len(STEPS)} of the Stage 1 build "
            f"order ({step.adr}){after}.{guard} The table is STEPS in "
            "scripts/copper_stage1.py. Reads config/config.yaml relative to the working "
            "directory, so run it from the repo root; takes no other options.")


def drive(spec: FeedSpec) -> None:
    """The body of a feed driver: parse the command line (none but ``--help``), take the
    stage lock named after the step (registries have no locking), start the run log and
    build the feed. ``--help`` builds and writes nothing."""
    step = _step_of(spec)
    argparse.ArgumentParser(description=driver_description(step)).parse_args()
    with stage_lock(step.name):
        start_run_log("data", spec.feed_id)
        run_feed(spec, acc_id=load_config("config/config.yaml").pipeline.acc_id)
