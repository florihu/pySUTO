"""
steps.py
========
The stage graph, written once: one :class:`Step` record per stage and one
:class:`DataLayout` for the ``data_dir`` tree.

The table :data:`STEP_TABLE` says which stage reads which run (``upstream``), which knob
protocol a stage has (``knobs``), whether its run directory may leave ``<data-dir>/proc``
(``relocatable``, a sweep's scratch store) and which flags are its own. Three
consumers read it and keep no copy:

* ``python -m pysuto <step>`` (:mod:`pysuto.__main__`): :meth:`Step.add_arguments`
  builds the subcommand and :meth:`Step.execute` runs it under the stage lock;
* :class:`pysuto.pipeline.Pipeline`: it starts each step as a fresh child
  ``python -m pysuto <step> ...`` with the command line :meth:`Step.argv` writes,
  so the pipeline and the person at the shell speak one grammar;
* :mod:`pysuto.stages`: the run directories come from :class:`DataLayout`.

The stage bodies (``stages.run_*``) are imported inside the functions that call them, so
that the pipeline reads the table without importing the solver.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Mapping, Optional

from pysuto.case import add_case_arg, case_from_args
from pysuto.config import load_config
from pysuto.knobs import add_knob_args, overrides_from_cli, write_run_id
from pysuto.logging import start_run_log
from pysuto.registry import stage_lock
from pysuto.registry.lock import children_join

# How a step's knobs are found: the fields of the case's section of that name, applied to
# the case before the run, or the UPPER_CASE constants of pysuto.stages.
SECTION_KNOBS = "section"
STAGE_KNOBS   = "stage"


@dataclass(frozen=True)
class DataLayout:
    """The tree under a ``data_dir``: ``proc/<stage>/`` run stores, ``input/`` registries,
    ``logs/``. Paths are not knobs (ADR 0045): every stage takes the ``data_dir`` and
    derives them here."""
    data_dir: str

    @property
    def proc(self) -> str:
        return os.path.join(self.data_dir, "proc")

    @property
    def input(self) -> str:
        return os.path.join(self.data_dir, "input")

    @property
    def logs(self) -> str:
        return os.path.join(self.data_dir, "logs")

    @property
    def feed_registry(self) -> str:
        return os.path.join(self.proc, "feed", "registry")

    def stage_dir(self, stage: str) -> str:
        """``<data_dir>/proc/<stage>``: the run store of a stage (also ``acc``)."""
        return os.path.join(self.proc, stage)


@dataclass(frozen=True)
class Flag:
    """A stage-specific command-line flag: ``dest`` is the keyword of the stage function
    that receives its value; a value of ``None`` is not passed."""
    flag:   str
    dest:   str
    kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Step:
    """One stage of the pipeline.

    ``upstream`` is the stage whose run this one reads (``imp`` reads the feed run ids,
    the first stage reads nothing); ``knobs`` is :data:`SECTION_KNOBS`,
    :data:`STAGE_KNOBS` or ``None`` (no ``--set``); ``run_gb`` is the disk one run
    writes, in GB (a sweep's pre-flight guard); ``relocatable`` means the run directory
    may be anywhere, which a sweep uses; ``config`` means ``--config`` may replace the
    case's acc id; ``runner`` names the function of :mod:`pysuto.stages`; ``flags`` are
    the flags of this stage alone.
    """
    name:        str
    summary:     str
    runner:      str
    upstream:    Optional[str] = None
    knobs:       Optional[str] = None
    run_gb:      float = 0.0
    relocatable: bool = False
    config:      bool = False
    flags:       tuple = ()

    # ------------------------------------------------------------------
    def dirs(self) -> tuple:
        """The stages whose run directory this step takes as ``--<stage>-dir``: its
        upstream, if relocatable, and itself, if relocatable."""
        return tuple(s for s in (self.upstream, self.name)
                     if s is not None and find_step(s).relocatable)

    def knob_space(self, case) -> tuple:
        """``(names, defaults)`` of this step's knobs on ``case``."""
        if self.knobs == SECTION_KNOBS:
            defaults = getattr(case, self.name).knobs()
            return tuple(defaults), defaults
        # cycle: stages imports DataLayout from this module
        from pysuto import stages
        return tuple(stages.OPT_KNOBS), stages.opt_defaults()

    # ------------------------------------------------------------------
    def add_arguments(self, parser) -> None:
        """The grammar of ``python -m pysuto <name>``."""
        add_case_arg(parser, default=None)
        parser.add_argument("--data-dir", required=True,
                            help="Data root holding proc/ and input/; logs go to "
                                 "<data-dir>/logs.")
        parser.add_argument("--label", default=None,
                            help="Label of the run (default: the case id).")
        if self.upstream == "feed":
            parser.add_argument("--feed-run-id", action="append", required=True,
                                dest="upstream", metavar="FEED_RUN_ID",
                                help="Feed run id to include; repeat for each feed. A "
                                     "feed id (e.g. baci) is also accepted: its latest "
                                     "run wins.")
        elif self.upstream is not None:
            parser.add_argument(f"--{self.upstream}-run-id", required=True,
                                dest="upstream",
                                metavar=f"{self.upstream.upper()}_RUN_ID",
                                help=f"The {self.upstream} run this step reads.")
        if self.config:
            parser.add_argument("--config", default=None,
                                help="Config whose pipeline.acc_id replaces the case's "
                                     "acc id (default: the case's).")
        for stage in self.dirs():
            parser.add_argument(f"--{stage}-dir", default=None,
                                help=f"Where the {stage} run is "
                                     f"{'written' if stage == self.name else 'read from'}"
                                     f" (default <data-dir>/proc/{stage}).")
        for flag in self.flags:
            parser.add_argument(flag.flag, dest=flag.dest, **flag.kwargs)
        if self.knobs is not None:
            add_knob_args(parser)
        else:
            parser.add_argument("--run-id-file", default=None, metavar="PATH",
                                help="Write the persisted run id to PATH.")

    def argv(self, case: str, data_dir: str, label: str, upstream, *,
             config: Optional[str] = None, dirs: Optional[Mapping[str, str]] = None,
             knobs: Mapping[str, object] = ()) -> list:
        """The arguments after ``python -m pysuto`` that run this step: ``upstream`` is
        the feed run ids (a sequence) or the run id of the upstream stage, ``dirs`` maps
        a stage to its run directory (only the stages of :meth:`dirs` are used) and
        ``knobs`` are written as ``--set KNOB=repr(value)``."""
        out = [self.name, f"--case={case}", f"--data-dir={data_dir}", f"--label={label}"]
        if self.upstream == "feed":
            out += [f"--feed-run-id={r}" for r in upstream]
        elif self.upstream is not None:
            out.append(f"--{self.upstream}-run-id={upstream}")
        if self.config and config is not None:
            out.append(f"--config={config}")
        out += [f"--{s}-dir={dirs[s]}" for s in self.dirs() if s in (dirs or {})]
        out += [f"--set={k}={v!r}" for k, v in dict(knobs).items()]
        return out

    # ------------------------------------------------------------------
    def run(self, case, upstream, label: str, knobs: Optional[dict] = None, *,
            data_dir: str, dirs: Optional[Mapping[str, str]] = None, **options) -> str:
        """Run this stage in this process and return its run id (``feed``: the feed run
        ids, one per line). ``case`` already carries the section ``knobs`` of a
        ``"section"`` step; ``dirs`` maps a stage to its run directory; ``options`` are
        the values of this step's flags. Takes no lock and starts no log."""
        # cycle: stages imports DataLayout from this module
        from pysuto import stages
        kwargs = {f"{s}_dir": path for s, path in (dirs or {}).items()
                  if s in self.dirs()}
        kwargs.update(options)
        if self.knobs is not None:
            kwargs["overrides"] = knobs
        return getattr(stages, self.runner)(case, upstream, label, data_dir=data_dir,
                                            **kwargs)

    def execute(self, args, parser) -> str:
        """Run the step ``args`` (the parsed subcommand) describe, under the stage lock
        of its data dir, and return its run id. A bad ``--set`` or case ends the command
        through ``parser.error`` (exit 2) before anything is loaded."""
        case = case_from_args(parser, args)
        layout = DataLayout(args.data_dir)
        if self.config and args.config is not None:
            case = replace(case, acc_id=load_config(args.config).pipeline.acc_id)
        knobs = None
        if self.knobs is not None:
            names, defaults = self.knob_space(case)
            knobs = overrides_from_cli(parser, args, names, defaults)
            if self.knobs == SECTION_KNOBS:
                case = case.with_knobs(self.name, knobs)
                validate = getattr(getattr(case, self.name), "validate", None)
                try:
                    if validate is not None:
                        validate()
                except ValueError as exc:
                    parser.error(str(exc))
        dirs = {s: getattr(args, f"{s}_dir") for s in self.dirs()
                if getattr(args, f"{s}_dir") is not None}
        options = {f.dest: getattr(args, f.dest) for f in self.flags
                   if getattr(args, f.dest) is not None}
        # registries have no locking: the stage lock serialises the steps, and the
        # processes a step starts (copper's Stage 1 builders) join its hold
        with stage_lock(self.name, root=layout.proc) as lock_path, \
                children_join(lock_path):
            start_run_log(layout.data_dir, f"step_{self.name}")
            run_id = self.run(case, args.upstream if self.upstream else None,
                              args.label or case.id, knobs, data_dir=args.data_dir,
                              dirs=dirs, **options)
        write_run_id(args.run_id_file, run_id)
        return run_id


# The stage graph. A step's position is its order in a chain.
STEP_TABLE = (
    Step("feed", "Run the case's Stage 1 hook (builds the feed runs).", "run_feed"),
    Step("imp", "Stage 2: collect, aggregate and impute the feed runs.", "run_imp",
         upstream="feed", knobs=SECTION_KNOBS, run_gb=0.08, relocatable=True,
         config=True,
         flags=(Flag("--pin-inputs-from", "pin_inputs_from", dict(
             default=None, metavar="IMP_RUN_ID",
             help="Use every input version this imp run of <data-dir>/proc/imp "
                  "recorded in its sidecar, instead of the latest.")),)),
    Step("const", "Stage 3: build and persist the constraint run.", "run_const",
         upstream="imp", knobs=SECTION_KNOBS, run_gb=0.85, relocatable=True,
         config=True),
    Step("opt", "Stage 4: solve the sigma-weighted QP of a constraint run.", "run_opt",
         upstream="const", knobs=STAGE_KNOBS, run_gb=0.08,
         flags=(Flag("--prior-mode", "prior_mode", dict(
             default="cold", choices=("cold", "warm"),
             help="Solver prior mode: 'cold' (default) or 'warm'.")),)),
    Step("uncprop", "Stage 5: posterior sigma and intervals of an opt run.",
         "run_uncprop", upstream="opt"),
    Step("psut", "Stage 6: the tidy PSUT of an opt run, optionally its Sankeys.",
         "run_psut", upstream="opt",
         flags=(Flag("--primary", "primary", dict(
                    default=None, help="Valuation the views default to; every valuation "
                                       "is loaded (default: the case's, else the acc's "
                                       "content valuation).")),
                Flag("--timesteps", "timesteps", dict(
                    nargs="+", default=None,
                    help="Subset of timestep labels (default: every timestep).")),
                Flag("--sankey", "sankey", dict(
                    nargs="*", default=None, metavar="PERIOD",
                    help="Write the World supply-use and process-network Sankeys for "
                         "these periods (flag without values: the latest period).")),
                Flag("--figs-dir", "figs_dir", dict(
                    default=None, help="Directory for the Sankey HTML/PNG files "
                                       "(default figs/psut).")),
                Flag("--no-png", "png", dict(
                    action="store_false", help="Skip the static PNG copies (needs "
                                               "kaleido and a browser).")))),
)

ALL_STEPS = tuple(s.name for s in STEP_TABLE)


def find_step(name: str) -> Step:
    """The :class:`Step` named ``name``; ``KeyError`` listing the stages otherwise."""
    for s in STEP_TABLE:
        if s.name == name:
            return s
    raise KeyError(f"unknown step {name!r}; the steps are {', '.join(ALL_STEPS)}")
