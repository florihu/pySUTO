"""
steps.py
========
The stage graph, written once: one :class:`Step` record per stage. The ``data_dir`` tree
is :class:`pysuto.layout.DataLayout`.

The table :data:`STEP_TABLE` says which stage reads which run (``upstream``), whether a
stage has knobs (``knobs``: ``--set``, resolved by ``CaseSpec.knobs_for``), whether its
run directory may leave ``<data-dir>/proc`` (``relocatable``, a sweep's scratch store)
and which flags are its own. Three consumers read it and keep no copy:

* ``python -m pysuto <step>`` (:mod:`pysuto.__main__`): :meth:`Step.add_arguments`
  builds the subcommand and :meth:`Step.execute` runs it; the stage function it calls
  holds the stage lock;
* :class:`pysuto.pipeline.Pipeline`: it starts each step as a fresh child
  ``python -m pysuto <step> ...`` with the command line :meth:`Step.argv` writes,
  so the pipeline and the person at the shell speak one grammar;
* :mod:`pysuto.stages`: the run directories come from :class:`DataLayout`.

The stage bodies (``stages.run_*``) are imported inside the functions that call them, so
that the pipeline reads the table without importing the solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Optional

from pysuto.case import add_case_arg, case_from_args
from pysuto.config import load_config
from pysuto.knobs import add_knob_args, overrides_from_cli, write_run_id
from pysuto.layout import DataLayout
from pysuto.logging import start_run_log


@dataclass(frozen=True)
class Flag:
    """A command-line flag that belongs to one stage.

    A value of None is not passed to the stage function.

    Parameters
    ----------
    flag : str
        The flag as typed, for example ``--prior-mode``.
    dest : str
        The keyword of the stage function that receives the value.
    kwargs : dict, optional
        The keyword arguments of ``argparse.ArgumentParser.add_argument``.
    """
    flag:   str
    dest:   str
    kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Step:
    """One stage of the pipeline.

    Parameters
    ----------
    name : str
        The stage and the subcommand of ``python -m pysuto``.
    summary : str
        The one-line help of the subcommand.
    runner : str
        The name of the function of ``pysuto.stages`` that runs the stage.
    upstream : str, optional
        The stage whose run this one reads: ``imp`` reads feed run ids, the first stage
        reads nothing.
    knobs : bool, default False
        The stage has a :class:`~pysuto.knobs.KnobSet` and takes ``--set``.
    run_gb : float, default 0.0
        The disk that one run writes, in GB; a sweep checks it before it starts.
    relocatable : bool, default False
        The run directory may be anywhere, which a sweep uses.
    config : bool, default False
        ``--config`` may replace the acc id of the case.
    flags : tuple of Flag, optional
        The flags of this stage alone.
    """
    name:        str
    summary:     str
    runner:      str
    upstream:    Optional[str] = None
    knobs:       bool = False
    run_gb:      float = 0.0
    relocatable: bool = False
    config:      bool = False
    flags:       tuple = ()

    # ------------------------------------------------------------------
    def dirs(self) -> tuple:
        """Return the stages whose run directory this step takes as ``--<stage>-dir``.

        Returns
        -------
        tuple of str
            The upstream stage if it is relocatable, then this stage if it is.
        """
        return tuple(s for s in (self.upstream, self.name)
                     if s is not None and find_step(s).relocatable)

    # ------------------------------------------------------------------
    def add_arguments(self, parser) -> None:
        """Add the arguments of ``python -m pysuto <name>`` to a parser.

        Parameters
        ----------
        parser : argparse.ArgumentParser
            The parser of the subcommand.
        """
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
        if self.knobs:
            add_knob_args(parser)
        else:
            parser.add_argument("--run-id-file", default=None, metavar="PATH",
                                help="Write the persisted run id to PATH.")

    def argv(self, case: str, data_dir: str, label: str, upstream, *,
             config: Optional[str] = None, dirs: Optional[Mapping[str, str]] = None,
             knobs: Mapping[str, object] = ()) -> list:
        """Return the arguments after ``python -m pysuto`` that run this step.

        Parameters
        ----------
        case : str
            The case, as ``--case`` takes it.
        data_dir : str
            The data directory.
        label : str
            The label of the run.
        upstream : sequence of str or str
            The feed run ids for the stage after the feeds, else the run id of the
            upstream stage.
        config : str, optional
            The ``--config`` file, for a stage that takes one.
        dirs : mapping, optional
            Stage to run directory; only the stages of :meth:`dirs` are used.
        knobs : mapping, optional
            The overrides, written as ``--set KNOB=repr(value)``.

        Returns
        -------
        list of str
            The command-line arguments.
        """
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
        """Run this stage in this process and return its run id.

        The stage function takes the stage lock; this method starts no log.

        Parameters
        ----------
        case : CaseSpec
            The case to run.
        upstream : object
            The input of the stage, as :meth:`argv` takes it.
        label : str
            The label of the run.
        knobs : dict, optional
            The overrides, which the stage function applies to its knobs.
        data_dir : str
            The data directory.
        dirs : mapping, optional
            Stage to run directory.
        **options
            The values of the flags of this step, by ``dest``.

        Returns
        -------
        str
            The run id; for the feed stage the feed run ids, one per line.
        """
        # cycle: stages imports this module
        from pysuto import stages
        kwargs = {f"{s}_dir": path for s, path in (dirs or {}).items()
                  if s in self.dirs()}
        kwargs.update(options)
        if self.knobs:
            kwargs["overrides"] = knobs
        return getattr(stages, self.runner)(case, upstream, label, data_dir=data_dir,
                                            **kwargs)

    def execute(self, args, parser) -> str:
        """Run the step that the parsed subcommand describes and return its run id.

        The stage function holds the stage lock of the data directory. A bad ``--set`` or
        case ends the command through ``parser.error`` (exit 2) before anything is loaded.

        Parameters
        ----------
        args : argparse.Namespace
            The parsed subcommand.
        parser : argparse.ArgumentParser
            The parser that reports a usage error.

        Returns
        -------
        str
            The run id.
        """
        case = case_from_args(parser, args)
        layout = DataLayout(args.data_dir)
        if self.config and args.config is not None:
            case = replace(case, acc_id=load_config(args.config).pipeline.acc_id)
        knobs = None
        if self.knobs:
            knobs = overrides_from_cli(parser, args, case.knob_defaults(self.name))
            try:
                case.knobs_for(self.name, knobs).validate()
            except ValueError as exc:
                parser.error(str(exc))
        dirs = {s: getattr(args, f"{s}_dir") for s in self.dirs()
                if getattr(args, f"{s}_dir") is not None}
        options = {f.dest: getattr(args, f.dest) for f in self.flags
                   if getattr(args, f.dest) is not None}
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
         upstream="feed", knobs=True, run_gb=0.08, relocatable=True,
         config=True,
         flags=(Flag("--pin-inputs-from", "pin_inputs_from", dict(
             default=None, metavar="IMP_RUN_ID",
             help="Use every input version this imp run of <data-dir>/proc/imp "
                  "recorded in its sidecar, instead of the latest.")),)),
    Step("const", "Stage 3: build and persist the constraint run.", "run_const",
         upstream="imp", knobs=True, run_gb=0.85, relocatable=True,
         config=True),
    Step("opt", "Stage 4: solve the sigma-weighted QP of a constraint run.", "run_opt",
         upstream="const", knobs=True, run_gb=0.08,
         flags=(Flag("--prior-mode", "prior_mode", dict(
             default="cold", choices=("cold", "warm"),
             help="Solver prior mode: 'cold' (default) or 'warm'.")),)),
    Step("uncprop", "Stage 5: posterior sigma and intervals of an opt run.",
         "run_uncprop", upstream="opt", knobs=True),
    Step("psut", "Stage 6: the tidy PSUT of an opt run, optionally its Sankeys.",
         "run_psut", upstream="opt", knobs=True,
         flags=(Flag("--timesteps", "timesteps", dict(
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
    """Return the :class:`Step` of a stage.

    Parameters
    ----------
    name : str
        The stage name.

    Returns
    -------
    Step
        The step named ``name``.

    Raises
    ------
    KeyError
        If the name is no stage; the message lists the stages.
    """
    for s in STEP_TABLE:
        if s.name == name:
            return s
    raise KeyError(f"unknown step {name!r}; the steps are {', '.join(ALL_STEPS)}")
