"""
pipeline.py
===========
The pipeline (GLOSSARY.md "Pipeline"): the stages composed as steps, so a **chain** of
runs can be produced with **knob** overrides from Python.

Each step runs in a fresh child process, ``python -m pysuto <step> ...``: the
subcommand of :mod:`pysuto.steps`, whose table says what each stage reads and takes, so
the pipeline and the person at the shell speak one grammar. The child resolves the case
reference the pipeline holds, calls the stage function of :mod:`pysuto.stages` and hands
the run id back through ``--run-id-file``. The overrides cross as ``--set KNOB=VALUE``
literals, parsed and type-checked by the knob protocol (:mod:`pysuto.knobs`). A child
frees its memory when it exits, which ADR 0045 measured one process does not do across
points. A step's stdout and stderr go to ``<log_dir>/<label>_<step>.log``; the parent
starts each child, which holds the stage lock of the data dir. The module never imports
the application's scripts or the cases (architecture.md, import direction): the parent and the child
resolve the case reference with the one resolver of :mod:`pysuto.case`.

    base  = Chain.from_opt_run("<opt run id>")
    pipe  = Pipeline(steps=("imp", "const", "opt"), base=base, case="<case>")
    chain = pipe.run({"imp.P_PROP": 1.5, "const.P_PROP": 1.5}, label="p = 1.5")

A chain can also start at Stage 1 and end at Stage 6: the steps are
:data:`ALL_STEPS`, ``python -m pysuto run --case <id> --from <stage> --to <stage>`` runs
them (:mod:`pysuto.__main__`), and a step past ``feed`` reads its upstream from the base
chain. The ``feed`` step is the case's Stage 1 hook (``CaseSpec.stage1``), run in its
child like every step; the ``feed`` step takes no knobs.

Override keys are ``<stage>.<KNOB>``, after scikit-learn's ``step__param``. Knobs that
must share one value across stages are listed in :data:`TIED`.

A :class:`Sweep` runs a set of chains that differ only in knob values and records them
as one resumable ``sweep`` run, after scikit-learn's ``ParameterSampler`` and
``ParameterGrid``: a **random** sweep (the default) draws ``n_points`` from the axes'
ranges with a seeded, scrambled Latin hypercube; a **grid** sweep runs every
combination of the axes' listed values::

    Sweep(pipeline, [Axis.interval(("imp.P_PROP", "const.P_PROP"), 1.1, 1.5),
                     Axis.interval("const.ANCHOR_CV", 0.005, 0.02, log=True),
                     Axis("imp.TIME_WINDOW", [2, 3, 5])],
          n_points=30, seed=20261021).run(label="knob sweep")
"""

from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import site
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import scipy
from scipy.stats import loguniform, qmc, uniform

import pysuto
from pysuto._provenance import now_iso
from pysuto.case import case_reference, resolve_case
from pysuto.logging import get_logger, utf8_stdio_env
from pysuto.registry import SweepRunRegistry
from pysuto.layout import DataLayout
from pysuto.steps import ALL_STEPS, STEP_TABLE, find_step

_log = get_logger("pysuto.pipeline")

# The stages a pipeline sweeps by default, in order: the stages whose knobs a sweep
# varies, Stages 2–4. Stage 5 and 6 have knobs too (``Pipeline(steps=...)`` takes them) but
# a sweep keeps no posterior or PSUT per point; every step a pipeline can run is
# :data:`~pysuto.steps.ALL_STEPS`.
STEPS = ("imp", "const", "opt")

# Knobs that must share one value whenever both stages run (the cross-stage Lp
# exponent: "P_PROP must match", the copper case's Stage 2 and Stage 3 sections).
TIED = (("imp.P_PROP", "const.P_PROP"),)

_TAIL_LINES = 40


@dataclass(frozen=True)
class Chain:
    """One lineage of runs through the pipeline (GLOSSARY.md "Chain").

    Parameters
    ----------
    feed_run_ids : tuple of str
        The feed runs.
    imp, const, opt, uncprop, psut : str, optional
        The run id of each stage; None when the chain has no run of that stage.
    """
    feed_run_ids: tuple
    imp:          Optional[str] = None
    const:        Optional[str] = None
    opt:          Optional[str] = None
    uncprop:      Optional[str] = None
    psut:         Optional[str] = None

    @classmethod
    def from_opt_run(cls, opt_run_id: str,
                     root: str = os.path.join("data", "proc")) -> "Chain":
        """Resolve the const, imp and feed runs of an opt run.

        The runs come from ``parents.upstream`` of the sidecars.

        Parameters
        ----------
        opt_run_id : str
            The opt run.
        root : str, default ``data/proc``
            The directory that holds the stage stores.

        Returns
        -------
        Chain
            The chain up to the opt run.
        """
        runs, stage = {"opt": opt_run_id}, "opt"
        while True:             # the table says which stage each one reads
            up = find_step(stage).upstream
            parents = _upstream(root, stage, runs[stage])
            if up == "feed":
                return cls(feed_run_ids=tuple(parents["feed_run_ids"]), **runs)
            runs[up] = parents[f"{up}_run_id"]
            stage = up

    def upstream_of(self, step: str):
        """Return the run or runs that a step reads in this chain.

        The table of ``pysuto.steps`` says which stage a step reads.

        Parameters
        ----------
        step : str
            The step.

        Returns
        -------
        tuple of str or str
            The feed run ids for ``imp``, else one run id.
        """
        up = find_step(step).upstream
        return tuple(self.feed_run_ids) if up == "feed" else getattr(self, up)


def _upstream(root: str, stage: str, run_id: str) -> dict:
    with open(os.path.join(root, stage, run_id, "metadata.json"), encoding="utf-8") as f:
        return json.load(f)["parents"]["upstream"]


class StepFailed(RuntimeError):
    """A step's child exited non-zero, or exited 0 without a run id.

    Parameters
    ----------
    step : str
        The step.
    returncode : int
        The exit code of the child.
    tail : str
        The end of the output of the child.
    log_path : str
        The log file of the step.
    """

    def __init__(self, step: str, returncode: int, tail: str, log_path: str) -> None:
        self.step, self.returncode = step, returncode
        self.tail, self.log_path = tail, log_path
        super().__init__(f"step {step!r} exited {returncode} (log {log_path}):\n{tail}")


def split_key(key: str) -> tuple[str, str]:
    """Split an override key into its stage and its knob.

    Parameters
    ----------
    key : str
        An override key, ``<stage>.<KNOB>``.

    Returns
    -------
    tuple of str
        ``(stage, knob)``; ``"const.ANCHOR_CV"`` gives ``("const", "ANCHOR_CV")``.

    Raises
    ------
    KeyError
        If the key names no stage.
    """
    stage, sep, knob = key.partition(".")
    if not sep or not knob:
        raise KeyError(f"override key {key!r} names no stage; expected <stage>.<KNOB>")
    return stage, knob


class Pipeline:
    """Run a contiguous slice of :data:`ALL_STEPS` as one chain.

    Parameters
    ----------
    steps : tuple of str, default ``STEPS``
        The stages to run, a contiguous slice of :data:`ALL_STEPS`.
    base : Chain, optional
        The chain that the upstream of the first step comes from. Stages outside
        ``steps`` keep the runs of the base chain in the result. A chain whose first step
        is ``feed`` needs none.
    cwd : str, optional
        The directory that ``data_dir``, ``config``, ``log_dir`` and ``run_dirs`` are
        relative to; None takes the working directory.
    log_dir : str, optional
        Where the stdout of each step is written, with the traceback of a failed step;
        None takes ``<data_dir>/logs/pipeline`` (``data`` when ``data_dir`` is None),
        relative to ``cwd``.
    run_dirs : mapping, optional
        For an imp or const step, the directory its run is written to and the next step
        reads it from, instead of ``<data_dir>/proc/<stage>``; a sweep's scratch store.
        A stage outside ``steps`` is always read from ``<data_dir>/proc``: it is the
        base's.
    case : str
        The case reference that every step runs (the ``--case`` string, required): an
        alias, a dotted module or a file path. The pipeline resolves it once with
        :func:`pysuto.case.resolve_case` to validate it, and each child resolves it again
        with the same function. A file path is made absolute against ``cwd`` here, and
        the children receive that form.
    data_dir : str, optional
        The data root of every step, which holds ``proc/`` and ``input/``, relative to
        ``cwd``; None takes ``data``. The file logs of the child go to
        ``<data_dir>/logs``.
    config : str, optional
        A config whose ``pipeline.acc_id`` replaces the acc id of the case in the imp and
        const steps, the only stages that read one.

    Notes
    -----
    The ``stage1`` hook of the case is the ``feed`` step.
    """

    def __init__(self, steps: tuple = STEPS, base: Optional[Chain] = None,
                 cwd: Optional[str] = None, log_dir: Optional[str] = None,
                 run_dirs: Optional[Mapping[str, str]] = None, *, case: str,
                 data_dir: Optional[str] = None,
                 config: Optional[str] = None) -> None:
        steps = tuple(steps)
        if not _is_contiguous_slice(steps):
            raise ValueError(f"steps {steps} must be a contiguous slice of {ALL_STEPS}")
        if base is None and steps[0] == "feed":
            base = Chain(feed_run_ids=())
        if base is None:
            raise ValueError("a pipeline needs a base chain for its first step's upstream")
        case = case_reference(case, cwd)
        spec = resolve_case(case)
        if "feed" in steps and spec.stage1 is None:
            raise ValueError(f"the feed step is the case's Stage 1 hook, and case "
                             f"{spec.id!r} declares none")
        if "feed" in steps and data_dir is None:
            raise ValueError("the feed step writes into a data dir; pass data_dir")
        self.steps       = steps
        self.base        = base
        self.case        = case
        self.data_dir    = None if data_dir is None else str(data_dir)
        self.cwd         = str(cwd or os.getcwd())
        self.config      = None if config is None else self._under_cwd(config)
        self.log_dir     = str(log_dir or os.path.join(
            DataLayout(os.path.join(self.cwd, self.data_dir or "data")).logs, "pipeline"))
        self.run_dirs    = {k: self._under_cwd(v) for k, v in (run_dirs or {}).items()}
        bad = [k for k in self.run_dirs
               if k not in steps or not find_step(k).relocatable]
        if bad:
            raise ValueError(f"run_dirs {bad}: only the pipeline's imp and const steps "
                             f"can write elsewhere than data/proc (steps {steps})")

    # ------------------------------------------------------------------
    def check_overrides(self, overrides: Mapping[str, object]) -> dict:
        """Group overrides by stage, refusing keys outside the steps and split ties.

        Parameters
        ----------
        overrides : mapping
            ``<stage>.<KNOB>`` to value.

        Returns
        -------
        dict
            Stage to ``{KNOB: value}``, one entry per step.

        Raises
        ------
        KeyError
            If a key names a stage outside the steps, or a step that takes no knobs.
        ValueError
            If tied knobs are not set together or not to one value.
        """
        by_stage: dict = {s: {} for s in self.steps}
        for key, value in overrides.items():
            stage, knob = split_key(key)
            if stage not in by_stage:
                raise KeyError(f"override {key!r}: stage {stage!r} is not among the "
                               f"pipeline's steps {self.steps}")
            if not find_step(stage).knobs:
                raise KeyError(f"override {key!r}: the {stage} step takes no knobs")
            by_stage[stage][knob] = value
        for tie in TIED:
            live = [k for k in tie if split_key(k)[0] in self.steps]
            given = [k for k in live if k in overrides]
            if given and len(given) != len(live):
                raise ValueError(f"tied knobs {' and '.join(live)} must be set together; "
                                 f"only {', '.join(given)} is")
            if len({repr(overrides[k]) for k in given}) > 1:
                got = ", ".join(f"{k}={overrides[k]!r}" for k in given)
                raise ValueError(f"tied knobs {' and '.join(live)} must share one value, "
                                 f"got {got}")
        return by_stage

    def run(self, overrides: Mapping[str, object], label: str) -> Chain:
        """Run every step with its overrides and return the new chain.

        The chain holds the runs of the base before the steps, the new runs, and no run
        after them.

        Parameters
        ----------
        overrides : mapping
            ``<stage>.<KNOB>`` to value.
        label : str
            The label of the runs.

        Returns
        -------
        Chain
            The new chain.
        """
        by_stage = self.check_overrides(overrides)
        chain = replace(self.base, **{s: None for s in _after(self.steps)})
        for step in self.steps:
            if step == "feed":
                chain = replace(chain, feed_run_ids=self._run_feed(label))
                continue
            rid = self.run_step(step, chain, by_stage[step], label)
            chain = replace(chain, **{step: rid})
        return chain

    def _under_cwd(self, path) -> str:
        """``path`` resolved against ``cwd`` (an absolute path stays as it is)."""
        return os.path.abspath(os.path.join(self.cwd, str(path)))

    def _data_root(self) -> str:
        return os.path.abspath(os.path.join(self.cwd, self.data_dir or "data"))

    def _run_feed(self, label: str) -> tuple:
        """The case's Stage 1 hook, in its child (which takes the stage lock: the feed
        registry has none of its own); returns the feed run ids it registered."""
        run_ids = self.run_step("feed", None, {}, label).split("\n")
        return tuple(run_ids)

    def run_step(self, step: str, upstream: Optional[Chain], knobs: Mapping[str, object],
                 label: str) -> str:
        """Run one stage in a child process.

        The child holds the stage lock of the data directory; a held lock fails the child
        and so the step. A child that exits non-zero raises :class:`StepFailed`.

        Parameters
        ----------
        step : str
            The stage to run.
        upstream : Chain, optional
            The chain whose runs the stage reads.
        knobs : mapping
            ``{KNOB: value}`` for the stage.
        label : str
            The label of the run.

        Returns
        -------
        str
            The run id; for the ``feed`` step the feed run ids, one per line.
        """
        os.makedirs(self.log_dir, exist_ok=True)
        slug = re.sub(r"[^\w.-]+", "_", label).strip("_") or "run"
        log_path = os.path.join(self.log_dir, f"{slug}_{step}.log")
        argv = self._argv(step, upstream, knobs, label)
        _log.info("step %s: %s", step, label)
        run_id = self._launch(argv, log_path)
        _log.info("step %s: %s", step, run_id.replace("\n", " "))
        return run_id

    def _argv(self, step: str, upstream: Optional[Chain], knobs, label) -> list:
        """The subcommand the child of ``step`` runs, from the table of
        :mod:`pysuto.steps`: knobs as ``--set KNOB=repr`` literals."""
        st = find_step(step)
        return st.argv(self.case, self._data_root(), label,
                       None if upstream is None else upstream.upstream_of(step),
                       config=self.config, dirs=self.run_dirs, knobs=knobs)

    def _launch(self, argv: list, log_path: str) -> str:
        """Run ``python -m pysuto <argv>`` in a fresh child from ``cwd``, with the
        directory of this process's ``pysuto`` first on its ``PYTHONPATH`` (a worktree or
        test parent never runs another checkout's code); return the run id the child
        wrote. Its stdout and stderr go to ``log_path``. A child that exits non-zero, or
        exits 0 without a run id, raises :class:`StepFailed`."""
        step = argv[0]
        env = _child_env()
        with tempfile.TemporaryDirectory() as tmp:
            run_id_file = os.path.join(tmp, "run_id")
            cmd = [sys.executable, "-m", "pysuto", *argv, f"--run-id-file={run_id_file}"]
            with open(log_path, "w", encoding="utf-8") as log:
                rc = subprocess.run(cmd, cwd=self.cwd, env=env, stdout=log,
                                    stderr=subprocess.STDOUT).returncode
            if rc != 0:
                raise StepFailed(step, rc, _tail(log_path), log_path)
            try:
                with open(run_id_file, encoding="utf-8") as f:
                    run_id = f.read().strip()
            except FileNotFoundError:
                run_id = ""
            if not run_id:
                raise StepFailed(step, rc, "the child exited 0 and wrote no run id\n"
                                 + _tail(log_path), log_path)
            return run_id


def _child_env() -> dict:
    """This process's environment for a step child, with the directory of this ``pysuto``
    first on ``PYTHONPATH`` so a worktree or test parent never runs another checkout's
    code. A site-packages directory (an installed wheel) is left off: the child finds it
    anyway, and ahead of the stdlib on ``PYTHONPATH`` it would shadow it. Both sides are
    compared resolved, since site-packages is often reached through a symlink."""
    src = Path(pysuto.__file__).resolve().parents[1]
    sites = {Path(p).resolve() for p in (*site.getsitepackages(), site.getusersitepackages())}
    env = utf8_stdio_env()
    if src not in sites:
        env["PYTHONPATH"] = os.pathsep.join(
            [str(src)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return env


def _after(steps: tuple) -> tuple:
    """The stages after a contiguous slice of :data:`ALL_STEPS`."""
    return ALL_STEPS[ALL_STEPS.index(steps[-1]) + 1:]


def _is_contiguous_slice(steps: tuple) -> bool:
    if not steps or steps[0] not in ALL_STEPS:
        return False
    i = ALL_STEPS.index(steps[0])
    return steps == ALL_STEPS[i:i + len(steps)]


def _tail(path: str, n: int = _TAIL_LINES) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-n:])


# =============================================================================
# Axis and Sweep (#105)
# =============================================================================

# Disk one run of each step writes, ``Step.run_gb`` (imp_20261019_165706_dd1ae143 80 MB,
# const_20261019_170151_13460e94 851 MB, opt_20261020_112726_2f451f31 74 MB) and the
# reserve a sweep leaves free; the pre-flight guard refuses a sweep that would not fit.
#: The disk that one run of each step writes, in GB, keyed by step name; a step that
#: writes none is absent.
STEP_GB    = {s.name: s.run_gb for s in STEP_TABLE if s.run_gb}
RESERVE_GB = 3.0
MODES      = ("random", "grid")


class Axis:
    """One knob, or a tied set of knobs that share one value, with its range.

    See GLOSSARY.md "Axis".

    Parameters
    ----------
    keys : str or tuple of str
        One ``<stage>.<KNOB>`` key, or a tuple of keys set to the same value.
    values : list or object
        A list of values, chosen from in a random sweep and the levels of a grid; or a
        frozen ``scipy.stats`` distribution (random sweeps only), drawn through its
        ``ppf``. :meth:`interval` builds the uniform or log-uniform one.
    """

    def __init__(self, keys, values) -> None:
        self.keys = (keys,) if isinstance(keys, str) else tuple(keys)
        if not self.keys:
            raise ValueError("an axis needs at least one key")
        if isinstance(values, (list, tuple)):
            if not values:
                raise ValueError(f"axis {self.keys}: empty value list")
            self.values = list(values)
        elif hasattr(values, "ppf"):
            self.values = values
        else:
            raise TypeError(f"axis {self.keys}: values must be a list or a frozen "
                            f"scipy.stats distribution, got {type(values).__name__}")

    @classmethod
    def interval(cls, keys, lo: float, hi: float, log: bool = False) -> "Axis":
        """Build an axis that is uniform on ``[lo, hi]``, or log-uniform.

        Parameters
        ----------
        keys : str or tuple of str
            The key or keys of the axis.
        lo, hi : float
            The range; ``lo < hi``.
        log : bool, default False
            Log-uniform, for a knob that spans decades, such as a σ floor.

        Returns
        -------
        Axis
            The axis.
        """
        if not lo < hi:
            raise ValueError(f"interval needs lo < hi, got [{lo}, {hi}]")
        return cls(keys, loguniform(lo, hi) if log else uniform(lo, hi - lo))

    @property
    def is_list(self) -> bool:
        """Whether the values are a list, not a distribution."""
        return isinstance(self.values, list)

    def sample(self, u: float):
        """Return the axis value at a unit coordinate.

        Parameters
        ----------
        u : float
            The coordinate in [0, 1].

        Returns
        -------
        object
            The value in equal bins over a list, or the quantile of a distribution.
        """
        if self.is_list:
            n = len(self.values)
            return _plain(self.values[min(int(u * n), n - 1)])
        return _plain(self.values.ppf(u))

    def describe(self) -> dict:
        """Return a JSON-safe statement of the axis, for the sidecar of the sweep.

        Returns
        -------
        dict
            The keys and the values, or the keys and the distribution.
        """
        if self.is_list:
            return {"keys": list(self.keys), "values": [_plain(v) for v in self.values]}
        dist = self.values
        return {"keys": list(self.keys), "distribution": dist.dist.name,
                "args": [_plain(a) for a in dist.args],
                "kwds": {k: _plain(v) for k, v in dist.kwds.items()}}


def _plain(v):
    """numpy scalars → Python scalars, so values repr and serialise as literals."""
    return v.item() if isinstance(v, np.generic) else v


class Sweep:
    """A set of chains that share the base of a pipeline and differ only in knob values.

    The chains run one after another and are recorded as one ``sweep`` run (GLOSSARY.md
    "Sweep").

    Parameters
    ----------
    pipeline : Pipeline
        The steps that every point runs and the base chain they start from.
    axes : sequence of Axis
        The varied knobs; no key may appear on two axes.
    mode : {"random", "grid"}, default "random"
        ``"random"`` needs ``n_points`` and ``seed``; ``"grid"`` takes list axes only
        and takes neither.
    n_points : int, optional
        The number of points of a random sweep.
    seed : int, optional
        The seed of the Latin hypercube of a random sweep.
    fixed : mapping, optional
        Overrides applied to every point under the values of the axes. Unless ``fixed``
        or an axis sets it, a sweep whose steps include ``opt`` passes
        ``opt.FEASIBILITY_CHECK = "none"``: an infeasible period still fails its point.
    keep_intermediate : bool, default True
        True keeps every run in ``data/proc``. False keeps only the runs of the last
        step: every earlier step writes to ``<scratch_dir>/<sweep id>/<stage>`` and its
        run is deleted as soon as no remaining point reuses it. The manifest still names
        it, so a point can be rebuilt from its overrides.
    scratch_dir : str, optional
        Where the dropped runs live meanwhile, such as ``default_scratch_dir()``
        (RAM-backed where the platform has ``/dev/shm``); needed when
        ``keep_intermediate`` is False. A run that survives its deletion raises.
    """

    def __init__(self, pipeline: Pipeline, axes: Sequence[Axis], mode: str = "random",
                 n_points: Optional[int] = None, seed: Optional[int] = None,
                 fixed: Optional[Mapping[str, object]] = None,
                 keep_intermediate: bool = True,
                 scratch_dir: Optional[str] = None) -> None:
        if mode not in MODES:
            raise ValueError(f"mode {mode!r}; expected one of {MODES}")
        if mode == "random" and (n_points is None or seed is None):
            raise ValueError("a random sweep needs n_points and seed")
        if mode == "grid" and (n_points is not None or seed is not None):
            raise ValueError("a grid sweep runs every combination; it takes no n_points "
                             "or seed")
        if mode == "random" and (not isinstance(n_points, int) or n_points < 1):
            raise ValueError(f"n_points must be a positive int, got {n_points!r}")
        axes = list(axes)
        if not axes:
            raise ValueError("a sweep needs at least one axis")
        keys = [k for ax in axes for k in ax.keys]
        if len(set(keys)) != len(keys):
            raise ValueError(f"a key appears on more than one axis: {keys}")
        if mode == "grid" and not all(ax.is_list for ax in axes):
            raise ValueError("a grid sweep needs list axes; draw from a distribution in a "
                             "random sweep")
        if not keep_intermediate and scratch_dir is None:
            raise ValueError("a sweep that keeps only its last step's runs needs a "
                             "scratch_dir for the others")
        self.pipeline, self.axes, self.mode = pipeline, axes, mode
        self.n_points, self.seed = n_points, seed
        self.keep_intermediate, self.scratch_dir = keep_intermediate, scratch_dir
        base_fixed = ({"opt.FEASIBILITY_CHECK": "none"}
                      if "opt" in pipeline.steps and "opt.FEASIBILITY_CHECK" not in keys
                      else {})
        self.fixed = base_fixed | dict(fixed or {})
        self._points = self._draw()
        for pt in self._points:
            pipeline.check_overrides(pt)

    # ------------------------------------------------------------------
    def points(self) -> list:
        """Return the overrides of every point, drawn once at declaration.

        The same seed gives the same points.

        Returns
        -------
        list of dict
            ``<stage>.<KNOB>`` to value, one dict per point.
        """
        return [dict(p) for p in self._points]

    def _draw(self) -> list:
        if self.mode == "grid":
            rows = itertools.product(*(ax.values for ax in self.axes))
            values = [[_plain(v) for v in row] for row in rows]
        else:
            u = qmc.LatinHypercube(d=len(self.axes), scramble=True,
                                   seed=self.seed).random(self.n_points)
            values = [[ax.sample(ui) for ax, ui in zip(self.axes, row)] for row in u]
        out = []
        for row in values:
            pt = dict(self.fixed)
            for ax, v in zip(self.axes, row):
                pt.update({k: v for k in ax.keys})
            out.append(pt)
        return out

    def _prefixes(self) -> list:
        """Per point and step, what decides that step's run: its own and every earlier
        step's overrides. Two points share a step's run exactly when these are equal."""
        out = []
        for pt in self._points:
            by_stage, pre, row = self.pipeline.check_overrides(pt), (), []
            for step in self.pipeline.steps:
                pre += (repr(sorted(by_stage[step].items())),)
                row.append(pre)
            out.append(row)
        return out

    def plan(self, indices: Optional[Sequence[int]] = None) -> dict:
        """Count the distinct runs that each step needs over some points.

        A step is rerun only when its own or an earlier step's overrides differ, so a
        sweep over solver knobs plans one imp and one const run.

        Parameters
        ----------
        indices : sequence of int, optional
            The points; None takes all.

        Returns
        -------
        dict
            Step to the number of runs.
        """
        idx = range(len(self._points)) if indices is None else indices
        pre = self._prefixes()
        return {step: len({pre[i][k] for i in idx})
                for k, step in enumerate(self.pipeline.steps)}

    def _scratch_steps(self) -> tuple:
        return () if self.keep_intermediate else self.pipeline.steps[:-1]

    def scratch_need_gb(self) -> float:
        """Return the room that the dropped runs of one point take in the scratch store.

        Points that share no run (a hypercube over imp knobs) hold the dropped runs of
        one point at a time; a grid whose points share runs can hold more.

        Returns
        -------
        float
            The room in GB; 0 when every run is kept.
        """
        return sum(STEP_GB[s] for s in self._scratch_steps())

    def disk_need_gb(self, indices: Optional[Sequence[int]] = None) -> float:
        """Return the disk that the planned runs write to ``data/proc``, plus a reserve.

        Parameters
        ----------
        indices : sequence of int, optional
            The points; None takes all.

        Returns
        -------
        float
            The disk in GB, including ``RESERVE_GB``.
        """
        return sum(STEP_GB[s] * n for s, n in self.plan(indices).items()
                   if s not in self._scratch_steps()) + RESERVE_GB

    def declaration(self) -> dict:
        """Return what defines the points of the sweep.

        Returns
        -------
        dict
            The declaration, as recorded in the sidecar and the manifest.
        """
        base = self.pipeline.base
        return {"base": {"feed_run_ids": list(base.feed_run_ids), "imp": base.imp,
                         "const": base.const, "opt": base.opt},
                "steps": list(self.pipeline.steps), "mode": self.mode,
                "n_points": len(self._points), "seed": self.seed,
                "axes": [ax.describe() for ax in self.axes],
                "fixed": {k: _plain(v) for k, v in self.fixed.items()},
                "keep_intermediate": self.keep_intermediate}

    # ------------------------------------------------------------------
    def run(self, label: str, resume: Optional[str] = None) -> str:
        """Run every point not yet done and return the sweep run id.

        Parameters
        ----------
        label : str
            The label of the runs.
        resume : str, optional
            The id of a sweep to continue.

        Returns
        -------
        str
            The sweep run id.

        Notes
        -----
        A new sweep is registered before its first point runs, with every point
        ``pending``; the manifest is rewritten after each step. A point whose step
        fails is recorded ``failed`` with the output tail and the sweep goes on;
        nothing is retried or loosened. Within a sweep a step whose upstream runs and
        overrides an earlier point already ran reuses that run. ``resume`` continues
        a sweep: it refuses a sweep declared differently or a checkout at another
        commit, and reruns every point not ``done``.
        """
        pl  = self.pipeline
        reg = SweepRunRegistry(DataLayout(os.path.join(pl.cwd, pl.data_dir or "data"))
                               .stage_dir("sweep"))
        decl = self.declaration()
        commit, dirty = _git_state(self.pipeline.cwd)
        if resume is None:
            self._check_disk(None)
            manifest = {"declaration": decl, "commit": commit, "points": [
                {"index": i, "overrides": {k: _plain(v) for k, v in pt.items()},
                 "status": "pending", "runs": {s: None for s in self.pipeline.steps},
                 "reused": [], "started_at": None, "finished_at": None, "error": None,
                 "log": None}
                for i, pt in enumerate(self._points)]}
            base = self.pipeline.base
            sid = reg.register(
                label=label, manifest=manifest,
                parents={"inputs": {}, "upstream": {
                    "feed_run_ids": list(base.feed_run_ids), "imp_run_id": base.imp,
                    "const_run_id": base.const, "opt_run_id": base.opt}},
                stage_config=decl | {"commit": commit, "dirty": dirty,
                                     "scipy": scipy.__version__},
                stage_summary=_summary(manifest, 0.0))
            manifest = reg.load_manifest(sid)
        else:
            sid, manifest = resume, reg.load_manifest(resume)
            if _canonical(manifest["declaration"]) != _canonical(decl):
                raise ValueError(f"sweep {sid} was declared differently; resume it with "
                                 f"the declaration in its sidecar")
            if manifest["commit"] != commit:
                raise RuntimeError(f"sweep {sid} ran at commit {manifest['commit']}, the "
                                   f"checkout is at {commit}; its points would not compare")
            drawn = [_canonical({k: _plain(v) for k, v in pt.items()})
                     for pt in self._points]
            if [_canonical(p["overrides"]) for p in manifest["points"]] != drawn:
                raise ValueError(f"sweep {sid}: this declaration's points were drawn "
                                 f"differently (another scipy?); resume it where it ran")
            if dirty:
                _log.warning("resuming sweep %s in a checkout with uncommitted changes to "
                             "tracked files; its points may not compare", sid)
            self._check_disk([p["index"] for p in manifest["points"]
                              if p["status"] != "done"])

        runner = self._runner(sid)
        memo = self._memo_from(manifest, runner)
        t0 = time.perf_counter()
        points = manifest["points"]
        for pos, pt in enumerate(points):
            if pt["status"] == "done":
                continue
            self._run_point(sid, pt, memo, reg, manifest, runner)
            self._release(pt, [q["index"] for q in points[pos + 1:]
                               if q["status"] != "done"], memo, runner)
        reg.update(sid, manifest=manifest,
                   stage_summary=_summary(manifest, time.perf_counter() - t0))
        if self._scratch_steps():          # after the save, so --resume finds the manifest
            _remove_scratch(os.path.join(self.scratch_dir, sid))
        return sid

    def _runner(self, sid: str) -> Pipeline:
        """The pipeline the points run: this one, its dropped steps sent to scratch."""
        if not self._scratch_steps():
            return self.pipeline
        p = self.pipeline
        dirs = {**p.run_dirs, **{s: os.path.join(self.scratch_dir, sid, s)
                                 for s in self._scratch_steps()}}
        return Pipeline(steps=p.steps, base=p.base, cwd=p.cwd, log_dir=p.log_dir,
                        run_dirs=dirs, case=p.case,
                        data_dir=p.data_dir, config=p.config)

    def _release(self, pt, remaining, memo, runner) -> None:
        """Delete the scratch runs of ``pt`` that no point in ``remaining`` will reuse."""
        pre = self._prefixes()
        for k, step in enumerate(self.pipeline.steps):
            rid = pt["runs"].get(step)
            if step not in self._scratch_steps() or rid is None:
                continue
            if any(pre[j][k] == pre[pt["index"]][k] for j in remaining):
                continue
            _remove_scratch(os.path.join(runner.run_dirs[step], rid))
            for key in [m for m, v in memo.items() if v == rid]:
                del memo[key]

    def _run_point(self, sid, pt, memo, reg, manifest, runner) -> None:
        i = pt["index"]
        by_stage = self.pipeline.check_overrides(self._points[i])
        pt.update(status="running", started_at=now_iso(), error=None, log=None, reused=[],
                  runs={s: None for s in self.pipeline.steps})
        reg.update(sid, manifest=manifest)
        chain = self.pipeline.base
        try:
            for step in self.pipeline.steps:
                key = _memo_key(step, chain, by_stage[step])
                if key in memo:
                    rid = memo[key]
                    pt["reused"].append(step)
                else:
                    rid = runner.run_step(step, chain, by_stage[step], f"{sid} p{i:03d}")
                    memo[key] = rid
                chain = replace(chain, **{step: rid})
                pt["runs"][step] = rid
                reg.update(sid, manifest=manifest)
            pt["status"] = "done"
        except StepFailed as exc:
            pt.update(status="failed", error=exc.tail, log=exc.log_path)
            _log.warning("sweep %s point %d failed in step %s (log %s)",
                         sid, i, exc.step, exc.log_path)
        pt["finished_at"] = now_iso()
        reg.update(sid, manifest=manifest)

    def _memo_from(self, manifest, runner) -> dict:
        """Steps already run by any point of this sweep and still on hand, keyed for
        reuse (a released scratch run, or one a reboot cleared, is not)."""
        memo: dict = {}
        for pt in manifest["points"]:
            by_stage = self.pipeline.check_overrides(self._points[pt["index"]])
            chain = self.pipeline.base
            for step in self.pipeline.steps:
                rid = pt["runs"].get(step)
                if rid is None or (step in self._scratch_steps() and not os.path.isdir(
                        os.path.join(runner.run_dirs[step], rid))):
                    break
                memo.setdefault(_memo_key(step, chain, by_stage[step]), rid)
                chain = replace(chain, **{step: rid})
        return memo

    def _check_disk(self, indices: Optional[Sequence[int]]) -> None:
        need = self.disk_need_gb(indices)
        free = shutil.disk_usage(self.pipeline.cwd).free / 1024 ** 3
        if free < need:
            raise RuntimeError(f"the sweep's planned runs {self.plan(indices)} need "
                               f"≈ {need:.2f} GB free ({RESERVE_GB} GB reserve included); "
                               f"{free:.2f} GB are free")
        if self._scratch_steps():
            os.makedirs(self.scratch_dir, exist_ok=True)
            need = self.scratch_need_gb()
            free = shutil.disk_usage(self.scratch_dir).free / 1024 ** 3
            if free < need:
                raise RuntimeError(f"the scratch store {self.scratch_dir} needs ≈ "
                                   f"{need:.2f} GB for one point's dropped runs; "
                                   f"{free:.2f} GB are free")


def default_scratch_dir() -> str:
    """A scratch store that exists on this platform: ``/dev/shm/pysuto-sweep`` (RAM-backed)
    where ``/dev/shm`` exists, else ``pysuto-sweep`` under ``tempfile.gettempdir()``."""
    if os.path.isdir("/dev/shm"):
        return "/dev/shm/pysuto-sweep"
    return os.path.join(tempfile.gettempdir(), "pysuto-sweep")


def _remove_scratch(path: str) -> None:
    """Delete a scratch directory; raise when anything of it is still there (Windows
    refuses to delete open files), never leave it behind silently."""
    if not os.path.exists(path):
        return
    try:
        shutil.rmtree(path)
    except OSError as exc:
        raise RuntimeError(f"the sweep could not delete its scratch run {path}: "
                           f"{exc}") from exc
    if os.path.exists(path):
        raise RuntimeError(f"the sweep's scratch run {path} is still there after its "
                           f"deletion")


def _canonical(obj) -> str:
    """One JSON form for values read back from a manifest and values in memory (a tuple
    and the list it serialises to compare equal)."""
    return json.dumps(obj, sort_keys=True)


def _memo_key(step: str, chain: Chain, knobs: Mapping[str, object]) -> tuple:
    return step, chain.upstream_of(step), repr(sorted(knobs.items()))


def _summary(manifest: dict, wall_s: float) -> dict:
    status = [p["status"] for p in manifest["points"]]
    return {"n_points": len(status),
            **{f"n_{s}": status.count(s) for s in ("done", "failed", "pending", "running")},
            "wall_s_last_run": wall_s}


# Variables that point git at a repository other than the one at cwd. A git hook
# exports them, so a sweep started from one would otherwise read the hook's repository.
GIT_LOCATION_VARS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                     "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_PREFIX")


def _git_state(cwd: str) -> tuple:
    """(HEAD commit, dirty tracked files) of the checkout at ``cwd``, (None, None)
    outside git."""
    env = {k: v for k, v in os.environ.items() if k not in GIT_LOCATION_VARS}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                          text=True, env=env)
    if head.returncode != 0:
        return None, None
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                            cwd=cwd, capture_output=True, text=True, env=env)
    return head.stdout.strip(), bool(status.stdout.strip())

