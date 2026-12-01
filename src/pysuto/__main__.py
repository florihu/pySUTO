"""
__main__.py
===========
``python -m pysuto run``: one command runs a chain of a case through the
six stages, each in a fresh child process, from a Stage 1 hook or a base chain
to any later stage::

    python -m pysuto run --case toy --from feed --to psut --data-dir /tmp/toy
    python -m pysuto run --case scripts/copper.py --from imp --base <opt> --data-dir data

``--case`` is required: a bundled alias (``toy``, ``toy_coproduct``), a dotted module
(``mylab.zinc``) or a file path (``./zinc_case.py``), each naming a module that declares a
:class:`~pysuto.case.CaseSpec` ``CASE`` (:func:`pysuto.case.resolve_case`, #187).

The stages are :data:`pysuto.steps.ALL_STEPS`. ``--from feed`` runs the case's Stage 1
hook (``CaseSpec.stage1``) and needs no base; any later ``--from`` takes its upstream
from ``--base <opt_run_id>`` (the base chain's parents, as ``Chain.from_opt_run``). Each
step is the subcommand of its name, below, started as a child with the ``--case``
reference; the command needs no ``scripts/`` directory. ``--data-dir`` is required, and a
relative one is relative to the working directory.

One stage alone, from an explicit upstream run, is the subcommand of its name, built from
the table of :mod:`pysuto.steps` (``--set KNOB=VALUE`` where the stage has knobs, its own
flags, ``--run-id-file``)::

    python -m pysuto feed    --case C --data-dir D
    python -m pysuto imp     --case C --data-dir D --feed-run-id F [--feed-run-id F2]
    python -m pysuto const   --case C --data-dir D --imp-run-id I
    python -m pysuto opt     --case C --data-dir D --const-run-id K [--prior-mode warm]
    python -m pysuto uncprop --case C --data-dir D --opt-run-id O
    python -m pysuto psut    --case C --data-dir D --opt-run-id O [--sankey 2020]

and the commands of :mod:`pysuto.commands`: ``acc``, ``solver-stats``, ``solve-diag``
and ``uncprop-diag``. A step prints the run id it persisted (``feed``: the feed run ids,
one per line).

Output: the command prints one line per stage it ran (``--from`` to ``--to``) to stdout,
the stage name and the run id(s) it produced (``feed`` lists its three feed runs), and
nothing else; the base chain's earlier runs are not listed; that is the
command's result, not a log. The log lines of the pipeline go to the logging handlers and
``<data-dir>/logs/``; each step's stdout and stderr are captured in
``<data-dir>/logs/pipeline/<slug>_<step>.log`` (the label, slugified).

``python -m pysuto tutorial [DEST]`` (#188) copies the eleven tutorial notebooks, their
README and the params template out of the installed package into a writable folder
(default ``./pysuto-tutorial``, which must not exist or be empty); open
``00_world.ipynb`` there with the ``python3`` kernel (``pip install "pysuto[tutorial]"``).

``python -m pysuto compare --data-dir D --base <leaf> [<leaf>] --new <leaf> [<leaf>]``
(#157) compares two chains array by array through their leaf run ids and exits 1 on any
difference; it writes nothing (:mod:`pysuto.compare`).
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import partial

from pysuto.case import add_case_arg, case_from_args
from pysuto.commands import COMMANDS
from pysuto.compare import CompareError, compare_chains, format_report
from pysuto.logging import configure_file_logs, use_utf8_stdio
from pysuto.pipeline import Chain, Pipeline
from pysuto.layout import DataLayout
from pysuto.steps import ALL_STEPS, STEP_TABLE
from pysuto.tutorial import copy_tutorial


def _parser() -> argparse.ArgumentParser:
    """The command's parser; each subparser carries ``func(args, parser) -> exit code``
    and its own ``parser`` for usage errors."""
    parser = argparse.ArgumentParser(prog="python -m pysuto")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, help, func):
        sp = sub.add_parser(name, help=help)
        sp.set_defaults(func=func, parser=sp)
        return sp

    run = add("run", "Run a chain of a case through the six stages.", _run_chain)
    add_case_arg(run, default=None)
    run.add_argument("--from", dest="first", choices=ALL_STEPS, default="feed",
                     help="First stage to run (default feed).")
    run.add_argument("--to", dest="last", choices=ALL_STEPS, default="psut",
                     help="Last stage to run (default psut).")
    run.add_argument("--base", default=None, metavar="OPT_RUN_ID",
                     help="Opt run whose chain supplies the upstream of a "
                          "--from past feed.")
    run.add_argument("--data-dir", required=True,
                     help="Data root with proc/ and input/; logs go to <data-dir>/logs.")
    run.add_argument("--config", default=None,
                     help="Config passed to the imp and const steps only.")
    run.add_argument("--label", default=None,
                     help="Label of every run past feed (default: the case id); the "
                          "feed step takes none.")
    for st in STEP_TABLE:
        st.add_arguments(add(st.name, st.summary, partial(_step_command, st)))
    for cmd in COMMANDS:
        cmd.add_arguments(add(cmd.name, cmd.summary, partial(_command, cmd)))
    tut = add("tutorial", "Copy the tutorial notebooks into a folder.", _tutorial)
    tut.add_argument("dest", nargs="?", default="pysuto-tutorial",
                     help="Folder to write; must not exist or be empty "
                          "(default ./pysuto-tutorial).")
    cmp = add("compare", "Compare two chains array by array; exit 1 on any "
                         "difference; writes nothing.", _compare)
    cmp.add_argument("--base", nargs="+", required=True, metavar="LEAF",
                     help="Leaf run id(s) of the reference chain; name both psut and "
                          "uncprop to cover a chain whose opt has two children.")
    cmp.add_argument("--new", nargs="+", required=True, metavar="LEAF",
                     help="Leaf run id(s) of the chain to check.")
    cmp.add_argument("--data-dir", required=True,
                     help="Data root whose proc/ holds both chains (read only).")
    return parser


def _step_command(st, args, parser) -> int:
    print(st.execute(args, parser))
    return 0


def _command(cmd, args, parser) -> int:
    cmd.run(args)
    return 0


def _tutorial(args, parser) -> int:
    try:
        written = copy_tutorial(args.dest)
    except FileExistsError as exc:
        parser.error(str(exc))
    print(f"{len(written)} files written to {args.dest}; open 00_world.ipynb")
    return 0


def _compare(args, parser) -> int:
    try:
        report = compare_chains(args.data_dir, args.base, args.new)
    except CompareError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_report(report))
    return 0 if report.identical else 1


def _run_chain(args, parser) -> int:
    case = case_from_args(parser, args)
    first, last = ALL_STEPS.index(args.first), ALL_STEPS.index(args.last)
    if first > last:
        parser.error(f"--from {args.first} comes after --to {args.last}")
    if args.first == "feed" and args.base is not None:
        parser.error("--base supplies the upstream of a --from past feed; "
                     "--from feed has none")
    if args.first != "feed" and args.base is None:
        parser.error(f"--from {args.first} needs --base <opt_run_id> for its upstream")
    configure_file_logs(DataLayout(args.data_dir).logs)
    base = None
    if args.base is not None:
        base = Chain.from_opt_run(args.base, root=DataLayout(args.data_dir).proc)
    try:
        pipeline = Pipeline(steps=ALL_STEPS[first:last + 1], base=base, cwd=os.getcwd(),
                            case=args.case, data_dir=args.data_dir,
                            config=args.config)
    except ValueError as exc:                   # e.g. a case without a Stage 1 hook
        parser.error(str(exc))
    chain = pipeline.run({}, label=args.label or case.id)
    for step in ALL_STEPS[first:last + 1]:     # the steps this command ran, no others
        ids = chain.feed_run_ids if step == "feed" else (getattr(chain, step),)
        print(f"{step:8s}{' '.join(ids)}")
    return 0


def main(argv=None) -> int:
    use_utf8_stdio()            # its own errors and run ids, like the steps it starts
    args = _parser().parse_args(argv)
    return args.func(args, args.parser)


if __name__ == "__main__":
    sys.exit(main())
