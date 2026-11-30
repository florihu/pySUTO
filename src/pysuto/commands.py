"""
commands.py
===========
The subcommands of ``python -m pysuto`` that are not stages of the chain (#244): the
accounting-structure build and the diagnostic re-renders. The stages themselves are the
table of :mod:`pysuto.steps`.

* ``acc --id ID --data-dir D`` — read the acc spec from the input registry
  (``D/input/acc/<ID>/current/``), register a new version when it changed, build the
  :class:`~pysuto.acc.AccountingStructure` and save it to ``D/proc/acc/<ID>/`` with its
  build record, an edge summary and the sector-pair counts (ADR 0046).
* ``solver-stats OPT_RUN_ID --data-dir D [--years Y ...|all]`` — the row-level edge and
  constraint CSVs of an opt run (``SolverStatsDiagnostic``), on demand (#46).
* ``solve-diag OPT_RUN_ID --data-dir D [--label L] [--regions R ...]`` — the
  ``SolverDiag`` portfolio of an opt run.
* ``uncprop-diag UNCPROP_RUN_ID --data-dir D [--label L] [--regions R ...]`` — the
  ``UncPropDiag`` portfolio of an uncprop run.

Each command is an :class:`Command`: ``add_arguments(parser)`` builds its grammar and
``run(args)`` does the work; :data:`COMMANDS` is the list ``__main__`` registers.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from pysuto import acc_store
from pysuto.acc import AccountingStructure, read_acc_spec_dir
from pysuto.acc_store import write_build_record
from pysuto.input_registry import InputRegistries
from pysuto.logging import get_logger, start_run_log
from pysuto.registry import stage_lock
from pysuto.steps import DataLayout

_log = get_logger("pysuto.commands")


@dataclass(frozen=True)
class Command:
    """A subcommand: its name, one-line help, grammar and body."""
    name:          str
    summary:       str
    add_arguments: Callable
    run:           Callable


def _add_data_dir(parser) -> None:
    parser.add_argument("--data-dir", required=True,
                        help="Data root holding proc/ and input/; logs go to "
                             "<data-dir>/logs.")


# =============================================================================
# acc
# =============================================================================

def build_acc(acc_path: Path, id: str, storage_dir: str) -> AccountingStructure:
    """Build from ``acc.json`` when *acc_path* holds it, else from root.ods + rules.ods
    (:func:`pysuto.acc.read_acc_spec_dir` picks the reader).

    Raises
    ------
    ValueError
        *acc_path* holds ``acc.json`` and any file of the ODS/CSV format: one of the two
        would be ignored.
    """
    return AccountingStructure.from_spec(read_acc_spec_dir(acc_path), id,
                                         storage_dir=storage_dir)


def build_edge_summary(acc: AccountingStructure) -> pd.DataFrame:
    """One row per admissible edge, annotated with sector/entity/region labels."""
    ei = acc.edge_index.copy()
    ni = acc.node_index
    for side, col in (("from", "from_id"), ("to", "to_id")):
        node_info = ni.loc[ei[col].values].reset_index(drop=True)
        ei[f"{side}_sector"] = node_info["sector"].values
        ei[f"{side}_entity"] = node_info["entity"].values
        ei[f"{side}_region"] = node_info["region"].values
    return ei[[
        "edge_id",
        "from_sector", "from_entity", "from_region",
        "to_sector",   "to_entity",   "to_region",
        "time", "valuation",
    ]]


def _add_acc_arguments(parser) -> None:
    parser.add_argument("--id", required=True,
                        help="Accounting-structure id (subfolder of <data-dir>/input/acc/ "
                             "and <data-dir>/proc/acc/).")
    _add_data_dir(parser)
    parser.add_argument("--label", default=None,
                        help="Optional human-readable label for the input acc registry "
                             "entry. Carried forward from the prior version if omitted.")


def run_acc(args) -> None:
    """Initialise the input registries, build the structure of ``args.id`` and save it
    with its edge summary under ``<data-dir>/proc/acc``."""
    layout = DataLayout(args.data_dir)
    start_run_log(layout.data_dir, "acc")
    out = layout.stage_dir("acc")

    label_overrides = {"acc": {args.id: args.label}} if args.label else None
    with stage_lock("acc", root=layout.proc):
        inputs = InputRegistries.initialize(root=layout.input,
                                            label_overrides=label_overrides)
    acc_entry = inputs.acc.entry(args.id)
    acc_path  = inputs.acc.resolve(args.id)

    _log.info("=" * 60)
    _log.info("  AccountingStructure — Initialisation")
    _log.info("=" * 60)
    _log.info("  id              : %s", args.id)
    _log.info("  input acc       : v%d (date=%s code=%s label=%r)",
              acc_entry["version"], acc_entry["date"],
              acc_entry["code"], acc_entry["label"])
    _log.info("  reading from    : %s", acc_path)
    _log.info("  output dir      : %s", out)
    _log.info("=" * 60)

    t0 = time.perf_counter()
    acc = build_acc(acc_path, args.id, out)
    _log.info("Structure built in %.1fs", time.perf_counter() - t0)

    print()
    print("=" * 60)
    print("  STRUCTURE STATISTICS")
    print("=" * 60)
    print(f"  Nodes              : {acc.n_nodes:>10,d}")
    print(f"  Time points        : {acc.n_timeps:>10,d}")
    print(f"  Valuations         : {acc.n_valtns:>10,d}")
    print(f"  Admissible edges   : {acc.n_edges:>10,d}")
    print()
    print(f"  Bounds summary     :  {acc.bounds.summary()}")

    edge_summary = build_edge_summary(acc)
    pair_counts  = (
        edge_summary
        .groupby(["from_sector", "to_sector"])
        .agg(
            n_edges        = ("edge_id", "count"),
            n_cross_region = ("from_region",
                              lambda x: (x.values != edge_summary.loc[x.index, "to_region"].values).sum()),
            n_time_vals    = ("time",
                              lambda x: x.nunique() * edge_summary.loc[x.index, "valuation"].nunique()),
        )
        .reset_index()
        .sort_values("n_edges", ascending=False)
    )
    print()
    print("=" * 60)
    print("  ADMISSIBLE EDGES BY SECTOR PAIR")
    print("=" * 60)
    print(pair_counts.to_string(index=False))

    cross = edge_summary[edge_summary["from_region"] != edge_summary["to_region"]]
    if len(cross) > 0:
        print()
        print("=" * 60)
        print("  CROSS-REGION EDGES (tradable flows only)")
        print("=" * 60)
        cr_counts = (
            cross.groupby(["from_sector", "to_sector"])["edge_id"]
                 .count().reset_index()
                 .rename(columns={"edge_id": "n_cross_region_edges"})
                 .sort_values("n_cross_region_edges", ascending=False)
        )
        print(cr_counts.to_string(index=False))
    else:
        print("\n  (no cross-region edges in admissible set)")

    print()
    _log.info("Saving structure …")
    acc_store.save(acc)
    write_build_record(out, acc_entry)          # the input entry it was built from
    out_dir = os.path.join(out, args.id)
    edge_summary.to_csv(os.path.join(out_dir, "edge_summary.csv"), index=False)
    pair_counts .to_csv(os.path.join(out_dir, "sector_pair_counts.csv"), index=False)
    _log.info("Edge summary + sector-pair counts saved under: %s", out_dir)
    _log.info("=" * 60)
    _log.info("  Done.  AccountingStructure saved to: %s", out_dir)
    _log.info("=" * 60)


# =============================================================================
# Diagnostic re-renders
# =============================================================================

def _add_stats_arguments(parser) -> None:
    parser.add_argument("opt_run_id",
                        help="Opt run id under <data-dir>/proc/opt/. The const run is "
                             "resolved from this run's sidecar.")
    _add_data_dir(parser)
    parser.add_argument("--years", nargs="+", default=["1995"],
                        help="Years to evaluate (space-separated), or 'all'. "
                             "Default: 1995")


def run_solver_stats(args) -> None:
    """Write the row-level edge and constraint CSVs of ``args.opt_run_id`` to its
    ``diag/`` directory."""
    # lazy: diag is a consumer; the table of commands is read without it
    from pysuto.diag import SolverDiag, SolverStatsDiagnostic
    layout = DataLayout(args.data_dir)
    start_run_log(layout.data_dir, "solver_stats")
    years = "all" if args.years == ["all"] else args.years
    _log.info("Loading SolverDiag from opt_run_id='%s'", args.opt_run_id)
    diag = SolverDiag.from_opt_id(args.opt_run_id, output_dir=layout.stage_dir("opt"),
                                  const_dir=layout.stage_dir("const"),
                                  acc_dir=layout.stage_dir("acc"))
    diag_dir = os.path.join(layout.stage_dir("opt"), args.opt_run_id, "diag")
    stats = SolverStatsDiagnostic(diag.results, diag.constraint_run, diag.acc,
                                  years=years, conditioning=diag.conditioning)
    paths = stats.write(diag_dir)
    _log.info("Wrote %d CSVs to %s", len(paths), diag_dir)


def _add_diag_arguments(parser) -> None:
    parser.add_argument("run_id", help="Run id of the stage to render.")
    _add_data_dir(parser)
    parser.add_argument("--label", default="",
                        help="Optional display label for figures (default: the run id).")
    parser.add_argument("--regions", nargs="*", default=None,
                        help="Restrict the figures (and CSVs) to edges and rows touching "
                             "these regions (filenames get a __<region> suffix).")


def run_solve_diag(args) -> None:
    """Render the ``SolverDiag`` portfolio of opt run ``args.run_id``."""
    # lazy: diag is a consumer; the table of commands is read without it
    from pysuto.diag import SolverDiag
    layout = DataLayout(args.data_dir)
    start_run_log(layout.data_dir, "solve_diag")
    _log.info("Loading SolverDiag from opt_run_id='%s'", args.run_id)
    diag = SolverDiag.from_opt_id(args.run_id, output_dir=layout.stage_dir("opt"),
                                  const_dir=layout.stage_dir("const"),
                                  acc_dir=layout.stage_dir("acc"), label=args.label)
    diag.summary()
    paths = diag.plot(timesteps=None, regions=args.regions or None)
    _log.info("Wrote %d files to %s", len(paths),
              os.path.join(layout.stage_dir("opt"), args.run_id, "diag"))


def run_uncprop_diag(args) -> None:
    """Render the ``UncPropDiag`` portfolio of uncprop run ``args.run_id``; its opt,
    const, imp and acc runs are read from ``<data-dir>/proc``."""
    # lazy: diag is a consumer; the table of commands is read without it
    from pysuto.diag import UncPropDiag
    layout = DataLayout(args.data_dir)
    start_run_log(layout.data_dir, "uncprop_diag")
    _log.info("Loading UncPropDiag from uncprop_run_id='%s'", args.run_id)
    diag = UncPropDiag.from_uncprop_id(
        args.run_id,
        uncprop_dir = layout.stage_dir("uncprop"),
        opt_dir     = layout.stage_dir("opt"),
        const_dir   = layout.stage_dir("const"),
        imp_dir     = layout.stage_dir("imp"),
        acc_dir     = layout.stage_dir("acc"),
        label       = args.label,
    )
    diag.summary()
    paths = diag.plot(regions=args.regions or None, timesteps=None)
    _log.info("Wrote %d files to %s", len(paths),
              os.path.join(layout.stage_dir("uncprop"), args.run_id, "diag"))


COMMANDS = (
    Command("acc", "Build and save the accounting structure of an id.",
            _add_acc_arguments, run_acc),
    Command("solver-stats", "Write the row-level edge and constraint CSVs of an opt run.",
            _add_stats_arguments, run_solver_stats),
    Command("solve-diag", "Render the SolverDiag portfolio of an opt run.",
            _add_diag_arguments, run_solve_diag),
    Command("uncprop-diag", "Render the UncPropDiag portfolio of an uncprop run.",
            _add_diag_arguments, run_uncprop_diag),
)
