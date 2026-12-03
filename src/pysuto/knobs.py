"""
knobs.py
========
The knobs of every stage: one :class:`KnobSet` per stage and the
command-line protocol through which a pipeline step overrides them.

A **knob** is an UPPER_CASE field of a stage's :class:`KnobSet` (GLOSSARY.md "Knob"): a
field of the case's section for Stages 2 and 3 (:mod:`pysuto.case`), a field of
:class:`OptKnobs`, :class:`UncpropKnobs` or :class:`PsutKnobs` for Stages 4–6, whose
defaults are the block below. A stage's values are resolved once, by
:meth:`pysuto.case.CaseSpec.knobs_for`: the defaults, the case's ``driver_knobs``, then
the overrides. A step with knobs adds two flags::

    --set KNOB=VALUE      (repeatable) VALUE is a Python literal, e.g. 1.5, "flows",
                          ("trade", "network"), None
    --run-id-file PATH    the step writes the run id it persisted to PATH

and parses the pairs against the stage's knobs and their current values. Values are
checked, never coerced: the type must be the current value's, with three allowances — an
``int`` for a ``float`` knob, ``None`` for any knob (the "off"), and any value for a knob
whose default is ``None``.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, fields, replace
from typing import ClassVar, Iterable, Mapping, Optional


def parse_overrides(pairs: Iterable[str], namespace: Mapping[str, object]) -> dict:
    """Parse ``KNOB=VALUE`` pairs into ``{KNOB: value}``.

    Parameters
    ----------
    pairs : iterable of str
        The ``--set`` arguments, in command-line order; a later pair wins.
    namespace : mapping
        Each knob's current value, :meth:`KnobSet.knobs`; its names are the only ones
        that may be overridden.

    Returns
    -------
    dict
        The parsed ``{KNOB: value}``, each value checked against the current one.

    Raises
    ------
    ValueError
        If a pair has no ``=``, or a VALUE is not a Python literal (a bare word is
        accepted for a ``str`` knob and for a knob whose default is ``None``).
    KeyError
        If a name is outside ``knobs``.
    TypeError
        If a value does not have the type of the current one.
    """
    knobs = tuple(namespace)
    out: dict = {}
    for pair in pairs:
        name, sep, text = pair.partition("=")
        name = name.strip()
        if not sep:
            raise ValueError(f"--set expects KNOB=VALUE, got {pair!r}")
        if name not in knobs:
            raise KeyError(f"{name!r} is not a knob of this stage; its knobs are "
                           f"{', '.join(knobs)}")
        default = namespace[name]
        try:
            value = ast.literal_eval(text.strip())
        except (ValueError, SyntaxError):
            if not (default is None or isinstance(default, str)):
                raise ValueError(f"--set {name}: {text!r} is not a Python "
                                 f"literal") from None
            value = text.strip()
        check_type(name, value, default)
        out[name] = value
    return out


def check_type(name: str, value: object, default: object) -> None:
    """Raise ``TypeError`` unless ``value`` may replace the knob's current value
    ``default`` (the rules in the module docstring); shared by ``--set`` and
    :meth:`KnobSet.with_knobs`."""
    if value is None or default is None:
        return
    if isinstance(default, bool) or isinstance(value, bool):
        ok = type(value) is type(default)
    elif isinstance(default, float):
        ok = isinstance(value, (int, float))
    else:
        ok = type(value) is type(default)
    if not ok:
        raise TypeError(f"--set {name}: expected {type(default).__name__} like the "
                        f"default {default!r}, got {type(value).__name__} {value!r}")


def add_knob_args(parser) -> None:
    """Add the knob flags to the parser of a step.

    The flags are ``--set KNOB=VALUE`` (repeatable, into ``knob_overrides``) and
    ``--run-id-file PATH``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser of the step.
    """
    parser.add_argument("--set", action="append", default=[], dest="knob_overrides",
                        metavar="KNOB=VALUE",
                        help="Override a knob of this stage (repeatable); VALUE is a "
                             "Python literal. See the stage's KnobSet.")
    parser.add_argument("--run-id-file", default=None, metavar="PATH",
                        help="Write the persisted run id to PATH (pysuto.pipeline).")


def write_run_id(path: str | None, run_id: str) -> None:
    """Write a run id and a newline to a file.

    Parameters
    ----------
    path : str or None
        The file; None writes nothing.
    run_id : str
        The run id.
    """
    if path is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{run_id}\n")


def overrides_from_cli(parser, args, knob_set: "KnobSet") -> dict:
    """Parse ``args.knob_overrides`` against the knobs of a knob set.

    A bad pair ends the command through ``parser.error`` (exit 2, a one-line message,
    no traceback) before anything is loaded.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser that reports a bad pair.
    args : argparse.Namespace
        The parsed arguments; ``knob_overrides`` holds the ``--set`` pairs.
    knob_set : KnobSet
        The knobs of the stage, with their current values.

    Returns
    -------
    dict
        The overrides for the stage function, which records them in
        ``stage_config["overrides"]``.
    """
    try:
        return parse_overrides(args.knob_overrides, knob_set.knobs())
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(exc.args[0] if exc.args else str(exc))


# =============================================================================
# The knob sets
# =============================================================================
@dataclass(frozen=True)
class KnobSet:
    """The knobs of one stage: its UPPER_CASE dataclass fields, nothing else.

    The stage's sidecar records the knobs through :meth:`recorded`: every knob under its
    lower-case name, except those ``RECORDS`` renames (``{KNOB: key}``; a dotted key
    nests, ``"time.window"``). A new knob is therefore recorded without a line of its
    own, and none can stay unrecorded.
    """

    RECORDS: ClassVar[Mapping[str, str]] = {}

    def knobs(self) -> dict:
        """Return every knob with its value.

        Returns
        -------
        dict
            ``{KNOB: value}`` for every UPPER_CASE field, in declaration order.
        """
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name.isupper()}

    def recorded(self) -> dict:
        """Return the knobs as the sidecar of the stage records them.

        ``RECORDS`` merges over the class and its bases.

        Returns
        -------
        dict
            ``{key: value}`` for ``stage_config``, with a tuple as a list and a dotted
            key as a nested dict.

        Raises
        ------
        ValueError
            If a name in ``RECORDS`` is no knob field, or two knobs record under one key.
        """
        records: dict = {}
        for cls in reversed(type(self).__mro__):
            records.update(cls.__dict__.get("RECORDS", {}))
        knobs = self.knobs()
        bad = [k for k in records if k not in knobs]
        if bad:
            raise ValueError(f"{type(self).__name__}.RECORDS names {bad}, which are not "
                             f"knobs; its knobs are {', '.join(knobs)}")
        out: dict = {}
        taken: dict = {}
        for name, value in knobs.items():
            key = records.get(name, name.lower())
            if key in taken:
                raise ValueError(f"{type(self).__name__}: the knobs {taken[key]} and "
                                 f"{name} both record as {key!r}")
            taken[key] = name
            node = out
            *path, leaf = key.split(".")
            for part in path:
                node = node.setdefault(part, {})
            node[leaf] = list(value) if isinstance(value, tuple) else value
        return out

    def with_knobs(self, overrides: Mapping[str, object]) -> "KnobSet":
        """Return this set with some knob fields replaced.

        A value is checked, never coerced, by the rules of ``--set``
        (``check_type``).

        Parameters
        ----------
        overrides : mapping
            ``{KNOB: value}``.

        Returns
        -------
        KnobSet
            A new set of the same class.

        Raises
        ------
        KeyError
            If a name is not a knob.
        TypeError
            If a value does not have the type of the knob.
        """
        knobs = self.knobs()
        bad = [k for k in overrides if k not in knobs]
        if bad:
            raise KeyError(f"{bad} are not knobs of {type(self).__name__}; its knobs are "
                           f"{', '.join(knobs)}")
        for name, value in overrides.items():
            check_type(name, value, knobs[name])
        return replace(self, **overrides)

    def validate(self) -> None:
        """Raise ``ValueError`` when the knobs contradict each other.

        A set whose knobs are independent has nothing to check.
        """


# =============================================================================
# Stages 4–6: the tuning constants the library runs with, so that it needs no scripts
# =============================================================================
# USER CONFIGURATION
# Each field keeps the value it had as a constant of its driver. ``--set`` and a
# pipeline step's knobs override a field; a case replaces some through
# ``CaseSpec.driver_knobs`` (ADR 0045: a knob is overridden at the command boundary).
# Paths are not knobs: ``data_dir`` and its ``proc/`` subdirectories are arguments.

@dataclass(frozen=True)
class OptKnobs(KnobSet):
    """Stage 4: the σ-weighted QP of a constraint run.

    Parameters
    ----------
    TIMESTEPS : tuple of str, optional
        The periods to solve; None solves all the periods of the run.
    FEASIBILITY_CHECK : {"all", "none"}
        Which years the probe checks before any solve. ``"all"`` runs a zero-objective QP
        per year over its hard rows and bounds; ``"none"`` skips it. A ``failed`` status
        of a year raises with or without the probe, which only localises it.
    MAX_ITER : int
        The iteration cap of Clarabel.
    TOL_FEAS : float
        The feasibility tolerance at which Clarabel stops (ADR 0039).
    TOL_GAP_ABS : float
        The absolute duality gap at which Clarabel stops.
    TOL_GAP_REL : float
        The duality gap, relative to the cost of the backend, at which Clarabel stops.
    REDUCED_TOL_FEAS : float
        The feasibility tolerance that accepts the numerical floor as ``AlmostSolved``.
    REDUCED_TOL_GAP_ABS : float
        The absolute gap that accepts the numerical floor as ``AlmostSolved``.
    REDUCED_TOL_GAP_REL : float
        The relative gap that accepts the numerical floor as ``AlmostSolved``.
    N_WORKERS : int
        The threads that solve cold years concurrently; 1 is the serial loop, the only
        value that ``--prior-mode warm`` accepts.
    DIRECT_SOLVE_METHOD : str
        The linear solver of Clarabel for the period QPs.
    QP_VARIABLES : {"defects", "flows"}
        The decision variables of the period QP: ``"flows"`` solves for ``a``,
        ``"defects"`` for ``d = a − a_prior``.
    """

    TIMESTEPS: Optional[tuple] = None    # None → all timesteps in the run
    # Feasibility pre-check: which years the probe checks before any solve — "all" (a
    # zero-objective QP per year over its hard rows and bounds, on the same N_WORKERS
    # threads as the solves; ADR 0042 replaced the full-G first-year probe, ≈ 7 of
    # Stage 4's ≈ 11 min) or "none" (#104: a sweep point). Each year's QP reports its own
    # status anyway: a `failed` status raises with or without the probe, which only
    # localises it.
    FEASIBILITY_CHECK: str = "all"
    # Clarabel iteration cap. The default (200) is too low for the pinned, soft-stock
    # 1.37M-row phase-1 feasibility QP (converges but not within 200 iters → spurious
    # MaxIterations reported as infeasible). max_iter is a CAP, so easy runs still stop
    # early; raising it only helps the hard pinned scan. 2000 solves 1995 feasibility.
    MAX_ITER: int = 2000
    # Clarabel termination tolerances (measured in Round W.1, ADR 0039; the measurement
    # is in the REP roundW1-lower-bounds, "Solver-tolerance re-solve"). The former
    # production setting (gap_rel 1e-3 / feas 1e-7, reduced 1e-2 / 1e-5) stopped every
    # run while the cost was still falling by thousands per iteration
    # (const_20260929_120611_6ef43f64, year 2015), and the reported gap bounds nothing:
    # |objective| is dominated by the constant Σ(a0/σ)², and the dual cost at the stop
    # sits above the true optimum. With the lower-bound rows the same stop left W.1 far
    # short of its optimum. These tolerances run each year to its numerical floor
    # (InsufficientProgress after ~150–250 iterations, ≈ 30–60 s/year) and accept that
    # floor as AlmostSolved through the reduced tolerances (gap_rel 1e-5 is not reached
    # there, 1e-4 is).
    # #33 (ADR 0039 am. 2026-10-21): solved for the defects, every year of the final
    # chain reaches Solved at gap 1e-8 in 64–81 iterations within 0.2 of a certified
    # lower bound on J (opt_20261020_112726_2f451f31 vs opt_20261019_171746_3272682b:
    # Σ_t J −66,702).
    TOL_FEAS:            float = 1e-8
    TOL_GAP_REL:         float = 1e-8
    TOL_GAP_ABS:         float = 1e-8
    REDUCED_TOL_FEAS:    float = 1e-6
    REDUCED_TOL_GAP_REL: float = 1e-4
    REDUCED_TOL_GAP_ABS: float = 10.0
    # Parallel solve (#70): cold periods are independent QPs, so they run on
    # N_WORKERS threads, each with its own Clarabel instance; 1 = the serial loop,
    # the only setting --prior-mode warm accepts (a warm run is a chain). Each
    # period's linear solver is pinned to one thread: multi-threaded faer was slower
    # than one thread (1995 of const_20261012_113828_12c562c7: 48.0 s vs 34.9 s) and
    # gave the objective of opt_20261012_122124_40b1b370 bit for bit (#70).
    N_WORKERS:           int = os.cpu_count() or 1
    # Clarabel's linear solver for the period QPs. "faer" is what "auto" picked in
    # opt_20261012_122124_40b1b370 (sidecar linsolver_name). "qdldl" was rejected on
    # measurement (#72): on const_20261019_170151_13460e94 its period solves took 52 s
    # vs 234 s, but its posteriors were indistinguishable from faer's on the same QPs
    # (Σ_t J +1,337.5, +0.043 %, lower in 13/30 years; opt_20261020_090246_99da4a39 vs
    # opt_20261019_171746_3272682b), and Stage 4 fell only 745 → 563 s because the
    # feasibility probe dominates (ADR 0039 am.).
    DIRECT_SOLVE_METHOD: str = "faer"
    # The period QP's decision variables (#33): "flows" solves for a, so Clarabel's cost
    # is J − Σ(a_prior/σ_a)², a constant ≈ 1e6 against J ≈ 1e5; "defects" solves the
    # same QP for d = a − a_prior (q = 0, cost = J). Probed on
    # const_20261019_170151_13460e94, years 1995/2008/2009/2015/2016/2022
    # (scripts/explo/issue33_conditioning_probe.py): at feas/gap 1e-8 "defects" reached
    # Solved in every year in 71–81 iterations (20–22 s vs 52–68 s), its J within 0.2 of
    # a certified dual lower bound, while "flows" stopped 516–4,349 above that bound
    # (opt_20261019_171746_3272682b 945–4,363 above it), hard-row residuals ≤ 9e-7 kt vs
    # ≤ 1e-7 kt. The sidecar's objective stays J − Σ(a_prior/σ_a)² under both; gap_rel
    # is relative to Clarabel's own cost, so TOL_GAP_REL is ~10× tighter in absolute
    # terms under "defects". Measured on the full chain (#33, ADR 0039 am. 2026-10-21):
    # opt_20261020_112726_2f451f31 lowers Σ_t J by 66,702 (−2.13 % vs
    # opt_20261019_171746_3272682b) in 30/30 years; the feasibility probe has no
    # σ-weighted cost and is unaffected.
    QP_VARIABLES:        str = "defects"


@dataclass(frozen=True)
class UncpropKnobs(KnobSet):
    """Stage 5: the posterior σ and intervals of an opt run.

    Parameters
    ----------
    ALPHA : float
        The interval level: the intervals have coverage ``1 − ALPHA``.
    BIND_TOL : float
        The tolerance (kt) below which a hard inequality row binds: ``G·a* − c ≥
        −BIND_TOL``.
    RANK_TOL : float
        The pivot tolerance for hard rows that depend on the others.
    EXCLUDE_SCALE_TOTALS : bool
        If True, leave the scale totals out of ``S(t)``, an ablation.
    """

    ALPHA:                float = 0.05
    BIND_TOL:             float = 1e-6   # kt — a hard inequality row binds when
                                         # G·a* − c ≥ −BIND_TOL (#27)
    RANK_TOL:             float = 1e-10  # pivot tolerance for hard rows dependent on the
                                         # others (#27)
    EXCLUDE_SCALE_TOTALS: bool  = False  # True leaves the scale totals out of S(t),
                                         # an ablation (#87)


@dataclass(frozen=True)
class PsutKnobs(KnobSet):
    """Stage 6: the tidy PSUT of an opt run.

    Parameters
    ----------
    PRIMARY : str, optional
        The valuation that the PSUT views default to; None takes the content valuation
        of the acc. Every valuation is loaded.
    """

    PRIMARY: Optional[str] = None  # valuation the PSUT views default to (None: the acc's
                                   # content valuation; copper's case names CC); every
                                   # valuation is loaded
# END USER CONFIGURATION

# The knob sets of Stages 4–6; Stages 2 and 3 take theirs from the case's sections.
#: The knob set of each stage with knobs of its own (``opt``, ``uncprop``, ``psut``),
#: keyed by stage name.
STAGE_KNOB_SETS = {"opt": OptKnobs, "uncprop": UncpropKnobs, "psut": PsutKnobs}
