"""
commands.py
===========
The subcommands of ``python -m pysuto`` that are not stages of the chain: the
accounting-structure build and the diagnostic re-renders. The stages themselves are the
table of :mod:`pysuto.steps`.

* ``acc --id ID --data-dir D`` — read the acc spec from the input registry
  (``D/input/acc/<ID>/current/``), register a new version when it changed, build the
  :class:`~pysuto.acc.AccountingStructure` and save it to ``D/proc/acc/<ID>/`` with its
  build record, an edge summary and the sector-pair counts (ADR 0046).
* ``solver-stats OPT_RUN_ID --data-dir D [--years Y ...|all]`` — the row-level edge and
  constraint CSVs of an opt run (``SolverStatsDiagnostic``), on demand.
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
from pysuto.diag import SolverDiag, SolverStatsDiagnostic, UncPropDiag
from pysuto.input_registry import InputRegistries
from pysuto.logging import get_logger, start_run_log
from pysuto.registry import stage_lock
from pysuto.layout import DataLayout

_log = get_logger("pysuto.commands")


@dataclass(frozen=True)
class Command:
    """A subcommand of ``python -m pysuto`` that is no stage of the chain.

    Parameters
    ----------
    name : str
        The subcommand.
    summary : str
        The one-line help.
    add_arguments : callable
        ``add_arguments(parser)`` builds the grammar of the subcommand.
    run : callable
        ``run(args)`` does the work for the parsed arguments.
    """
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
    """Build an accounting structure from the spec in a directory.

    :func:`pysuto.acc.read_acc_spec_dir` picks the reader: ``acc.json`` when the
    directory holds it, else the ODS or CSV files.

    Parameters
    ----------
    acc_path : pathlib.Path
        The directory of the spec.
    id : str
        The id of the accounting structure.
    storage_dir : str
        The directory the structure is stored in.

    Returns
    -------
    AccountingStructure
        The built structure.

    Raises
    ------
    ValueError
        *acc_path* holds ``acc.json`` and any file of the ODS/CSV format: one of the two
        would be ignored.
    """
    return AccountingStructure.from_spec(read_acc_spec_dir(acc_path), id,
                                         storage_dir=storage_dir)


def build_edge_summary(acc: AccountingStructure) -> pd.DataFrame:
    """Return one row per admissible edge, annotated with sector, entity and region labels.

    Parameters
    ----------
    acc : AccountingStructure
        The built structure.

    Returns
    -------
    pandas.DataFrame
        The columns ``edge_id``, the ``from_*`` and ``to_*`` sector, entity and region,
        ``time`` and ``valuation``.
    """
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


def _pair_counts(edge_summary: pd.DataFrame) -> pd.DataFrame:
    """Edges, cross-region edges and time-valuation cells per (from, to) sector pair."""
    def n_cross(x):
        return (x.values != edge_summary.loc[x.index, "to_region"].values).sum()

    def n_cells(x):
        return x.nunique() * edge_summary.loc[x.index, "valuation"].nunique()

    return (edge_summary.groupby(["from_sector", "to_sector"])
            .agg(n_edges=("edge_id", "count"), n_cross_region=("from_region", n_cross),
                 n_time_vals=("time", n_cells))
            .reset_index().sort_values("n_edges", ascending=False))


def _add_acc_arguments(parser) -> None:
    parser.add_argument("--id", required=True,
                        help="Accounting-structure id (subfolder of "
                             "<data-dir>/input/acc/ and <data-dir>/proc/acc/).")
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

    _log.info("Structure statistics: %d nodes, %d time points, %d valuations, "
              "%d admissible edges", acc.n_nodes, acc.n_timeps, acc.n_valtns, acc.n_edges)
    _log.info("Bounds summary: %s", acc.bounds.summary())

    edge_summary = build_edge_summary(acc)
    pair_counts = _pair_counts(edge_summary)
    _log.info("Admissible edges by sector pair:\n%s", pair_counts.to_string(index=False))
    cross = edge_summary[edge_summary["from_region"] != edge_summary["to_region"]]
    if len(cross) > 0:
        cr_counts = (
            cross.groupby(["from_sector", "to_sector"])["edge_id"]
                 .count().reset_index()
                 .rename(columns={"edge_id": "n_cross_region_edges"})
                 .sort_values("n_cross_region_edges", ascending=False)
        )
        _log.info("Cross-region edges (tradable flows only):\n%s",
                  cr_counts.to_string(index=False))
    else:
        _log.info("No cross-region edges in the admissible set")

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


def _solver_diag(layout: DataLayout, opt_run_id: str, label: str = "") -> SolverDiag:
    """The ``SolverDiag`` of an opt run of ``layout``, its structure from ``layout``."""
    return SolverDiag.from_opt_id(opt_run_id, output_dir=layout.stage_dir("opt"),
                                  const_dir=layout.stage_dir("const"),
                                  acc_dir=layout.stage_dir("acc"), label=label)


def run_solver_stats(args) -> None:
    """Write the row-level edge and constraint CSVs of ``args.opt_run_id`` to its
    ``diag/`` directory."""
    layout = DataLayout(args.data_dir)
    start_run_log(layout.data_dir, "solver_stats")
    years = "all" if args.years == ["all"] else args.years
    diag = _solver_diag(layout, args.opt_run_id)
    diag_dir = os.path.join(layout.stage_dir("opt"), args.opt_run_id, "diag")
    stats = SolverStatsDiagnostic(diag.run, diag.acc, years=years)
    _log.info("Wrote %d CSVs to %s", len(stats.write(diag_dir)), diag_dir)


def _add_diag_arguments(parser) -> None:
    parser.add_argument("run_id", help="Run id of the stage to render.")
    _add_data_dir(parser)
    parser.add_argument("--label", default="",
                        help="Optional display label for figures (default: the run id).")
    parser.add_argument("--regions", nargs="*", default=None,
                        help="Restrict the figures (and CSVs) to edges and rows touching "
                             "these regions (filenames get a __<region> suffix).")


def _render(diag, stage_dir: str, run_id: str, **plot) -> None:
    """Print the summary of ``diag`` and draw it into ``<stage_dir>/<run_id>/diag``."""
    diag.summary()
    paths = diag.plot(**plot)
    _log.info("Wrote %d files to %s", len(paths), os.path.join(stage_dir, run_id, "diag"))


def run_solve_diag(args) -> None:
    """Render the ``SolverDiag`` portfolio of opt run ``args.run_id``."""
    layout = DataLayout(args.data_dir)
    start_run_log(layout.data_dir, "solve_diag")
    _render(_solver_diag(layout, args.run_id, args.label), layout.stage_dir("opt"),
            args.run_id, timesteps=None, regions=args.regions or None)


def run_uncprop_diag(args) -> None:
    """Render the ``UncPropDiag`` portfolio of uncprop run ``args.run_id``; its opt,
    const, imp and acc runs are read from ``<data-dir>/proc``."""
    layout = DataLayout(args.data_dir)
    start_run_log(layout.data_dir, "uncprop_diag")
    diag = UncPropDiag.from_uncprop_id(
        args.run_id,
        uncprop_dir = layout.stage_dir("uncprop"),
        opt_dir     = layout.stage_dir("opt"),
        const_dir   = layout.stage_dir("const"),
        imp_dir     = layout.stage_dir("imp"),
        acc_dir     = layout.stage_dir("acc"),
        label       = args.label,
    )
    _render(diag, layout.stage_dir("uncprop"), args.run_id, regions=args.regions or None,
            timesteps=None)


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
