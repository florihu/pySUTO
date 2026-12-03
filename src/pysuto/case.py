"""
case.py
=======
A **case** as a typed declaration (GLOSSARY.md "Case", #26 §3, #120): the
:class:`CaseSpec` a case module instantiates (``CASE``) and the Stage 2 and Stage 3
drivers build from.

A case declares one section per stage. A section is a frozen dataclass whose
UPPER_CASE fields are the stage's **knobs** (GLOSSARY.md "Knob") at the case's
values, and whose lowercase fields are the case's selectors and builders — plain
functions over a :class:`CaseContext` — and its other, non-knob values. The case
module subclasses :class:`ImpSection` and :class:`ConstSection` to declare its knob
fields; the library names none of them. ``--set KNOB=VALUE`` replaces a knob field
(:meth:`CaseSpec.knobs_for`), and a run records its section in its sidecar
(:meth:`CaseSpec.describe`).

The library never imports ``pysuto.tutorial`` by name: a case module sits at the top of
the import direction, beside the drivers. :func:`resolve_case` finds a case from the
string ``--case`` carries (#187) and imports a bundled alias's module only at call time,
through :data:`ALIASES`, a name-to-module table, so the pipeline, the drivers and a
step's child share one resolver without the library importing a case.
The module also hosts the drivers' ``--case`` argparse helpers, :func:`add_case_arg` and
:func:`case_from_args`; the latter ends a driver through ``parser.error`` on an unknown
reference.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import logging
import os
import sys
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Callable, ClassVar, Mapping, Optional

from pysuto._provenance import sha256_file
from pysuto.constraints.engine import EngineKnobs
from pysuto.impute import FillImputer
from pysuto.knobs import STAGE_KNOB_SETS, KnobSet
from pysuto.relation.sources import PAIR_ACCEPTS, TWIN_ACCEPTS, Fill, ParamSource

if TYPE_CHECKING:
    from pysuto.acc import AccountingStructure
    from pysuto.agg import AggregationResult
    from pysuto.input_registry import InputRegistries


@dataclass(frozen=True)
class Section(KnobSet):
    """One stage's part of a case: its knobs beside the callables and tables.

    The knobs are the UPPER_CASE fields (:class:`~pysuto.knobs.KnobSet`); the
    callables and tables are not knobs. The stage's sidecar records the knobs through
    :meth:`~pysuto.knobs.KnobSet.recorded`.
    """

    def stage_config(self, ctx) -> dict:
        """Return what the stage's sidecar records of this section.

        The result is ``recorded``, overlaid by the section's ``extra_config(ctx)``
        hook (``None`` is no hook), which wins on a shared key.

        Parameters
        ----------
        ctx : CaseContext
            The run's context, passed to the hook.

        Returns
        -------
        dict
            The recorded knobs and the hook's additions.
        """
        out = self.recorded()
        hook = getattr(self, "extra_config", None)
        if hook is not None:
            out.update(hook(ctx))
        return out

    def describe(self) -> dict:
        """Describe every field for a sidecar: values by value, functions by qualified name.

        Returns
        -------
        dict
            Field name to value, or to the qualified name of a function.
        """
        return {f.name: _describe(getattr(self, f.name)) for f in fields(self)}


def _describe(value):
    if callable(value):
        return f"{value.__module__}.{value.__qualname__}"
    return value


def _qualname(fn) -> Optional[str]:
    return None if fn is None else f"{fn.__module__}.{fn.__qualname__}"


@dataclass(frozen=True)
class FillEntry:
    """A cascade entry that is one ``pysuto.relation.sources.Fill`` of a params source.

    The entry is data until :meth:`build` reads the params registry through the context.

    Parameters
    ----------
    id : str
        The entry's id in the cascade.
    params_id : str
        Id of the params family the source reads.
    rule : str
        The direction rule of the :class:`~pysuto.impute.FillImputer`.
    sigma_rule : str, default "parametric"
        The σ rule of the imputer.
    twin : bool, default False
        The source's reading: True for the concordance twins, False for the per-pair
        rows.
    scope : callable, optional
        The writer scope as a function of the accounting structure; None means every
        endpoint of the source's relations.
    """
    id:         str
    params_id:  str
    rule:       str
    sigma_rule: str                = "parametric"
    twin:       bool               = False
    scope:      Optional[Callable] = None

    def build(self, ctx: "CaseContext") -> FillImputer:
        """Build the imputer of this entry.

        The source is resolved on ``ctx.acc`` from the registered params file, which the
        run records as a parent input.

        Parameters
        ----------
        ctx : CaseContext
            The run's context.

        Returns
        -------
        FillImputer
            The imputer of this entry.
        """
        spec = ctx.case.imp
        path = ctx.use_params(self.params_id)
        source = ParamSource.from_params(path, ctx.acc, twin=self.twin)
        fill = Fill(source, self.rule,
                    None if self.scope is None else self.scope(ctx.acc), id=self.id)
        kw = {"p": spec.P_PROP}
        if self.sigma_rule == "parametric":
            kw.update(q=spec.Q_REG, alpha_min=spec.ALPHA_MIN_REG)
        ctx.logger.info("C  built FillImputer id=%s (params=%s, %d relations)",
                        self.id, self.params_id, len(source))
        return FillImputer(fill, self.sigma_rule, **kw)

    def describe(self) -> dict:
        """Describe the entry for a sidecar.

        Returns
        -------
        dict
            The entry's source (params id and the param types read), rule, σ rule and
            scope name.
        """
        types = TWIN_ACCEPTS if self.twin else PAIR_ACCEPTS
        return {"kind": "fill", "id": self.id,
                "source": {"params_id": self.params_id, "param_types": sorted(types)},
                "rule": self.rule, "sigma_rule": self.sigma_rule,
                "scope": _qualname(self.scope)}


@dataclass(frozen=True)
class CascadeStep:
    """A cascade entry that is not a fill, for example a traversal of the network.

    Parameters
    ----------
    id : str
        The entry's id in the cascade.
    build : callable
        ``build(ctx)`` returns the imputer, whose ``id`` is the entry's.
    """
    id:    str
    build: Callable

    def describe(self) -> dict:
        """Describe the entry for a sidecar.

        Returns
        -------
        dict
            The kind, the id and the qualified name of ``build``.
        """
        return {"kind": "step", "id": self.id, "build": _qualname(self.build)}


@dataclass(frozen=True)
class ImpSection(Section):
    """The Stage 2 section (``python -m pysuto imp``).

    The imp sidecar records the knobs (``Section.recorded``) beside the generic
    keys. A case subclasses it to add its own knob fields.

    Parameters
    ----------
    cascade : tuple
        The fixpoint group as data: its entries (:class:`FillEntry`, :class:`CascadeStep`)
        in declaration order.
    terminal : callable
        ``terminal(ctx)`` returns the terminal imputers, run once after the cascade in
        the order listed (time, share, flat prior).
    pre_impute : callable, optional
        ``pre_impute(ctx)`` runs after aggregation and before the cascade is built; it
        may change ``ctx.agg_result`` in place. None is no hook.
    post_impute : callable, optional
        ``post_impute(ctx)`` runs after the imputation; it may change ``ctx.agg_result``
        in place. None is no hook.
    extra_config : callable, optional
        ``extra_config(ctx)`` returns what the recorded knobs do not hold (a value that
        is no knob, a knob recorded conditionally); it wins on a shared key.
    diag_year : str, optional
        The year the Stage 2 diagnostics focus on; None means the first year of the
        accounting structure's time range.
    CASCADE_ORDER : tuple, default ()
        The order the cascade entries run in; it must be a permutation of their ids
        (:meth:`ordered`). Empty means declaration order.
    CASCADE_MAX_ITER : int, default 10
        The cap on the passes of the fixpoint group.
    MIN_FLOW_KT : float, default 0.01
        The coverage threshold of the feed collector, in kt: a feed leg below it is not
        aggregated.
    P_PROP : float, default 1.3
        The Lp exponent of the aggregation, recorded as ``p``.
    Q_REG : float, default 3.0
        The exponent of a parametric fill, recorded as ``q``.
    ALPHA_MIN_REG : float, default 0.05
        The lower bound of a parametric fill, recorded as ``alpha_min``.
    """
    cascade:      tuple
    terminal:     Callable
    pre_impute:   Optional[Callable] = None
    post_impute:  Optional[Callable] = None
    extra_config: Optional[Callable] = None
    diag_year:    Optional[str] = None
    CASCADE_ORDER:    tuple = ()
    CASCADE_MAX_ITER: int   = 10
    MIN_FLOW_KT:      float = 0.01
    P_PROP:           float = 1.3
    Q_REG:            float = 3.0
    ALPHA_MIN_REG:    float = 0.05
    RECORDS: ClassVar[Mapping[str, str]] = {"P_PROP": "p", "Q_REG": "q",
                                            "ALPHA_MIN_REG": "alpha_min"}

    def ordered(self) -> list:
        """Return the cascade entries in the order of ``CASCADE_ORDER``.

        Returns
        -------
        list
            The entries, in ``CASCADE_ORDER`` (declaration order if it is empty).

        Raises
        ------
        ValueError
            If ``CASCADE_ORDER`` is not a permutation of the entries' ids: an unknown,
            repeated or missing id.
        """
        by_id = {e.id: e for e in self.cascade}
        order = tuple(self.CASCADE_ORDER) or tuple(by_id)
        if len(by_id) != len(self.cascade) or sorted(order) != sorted(by_id):
            raise ValueError(f"CASCADE_ORDER {order} must be a permutation of "
                             f"{tuple(e.id for e in self.cascade)}")
        return [by_id[k] for k in order]

    def describe(self) -> dict:
        """Describe the section for a sidecar.

        Returns
        -------
        dict
            :meth:`Section.describe` with the cascade as its entries' records.
        """
        return {**super().describe(), "cascade": [e.describe() for e in self.cascade]}

    def validate(self) -> None:
        """Check that the knob values can run.

        Raises
        ------
        ValueError
            If ``CASCADE_ORDER`` is no permutation of the cascade's ids.
        """
        self.ordered()

    def imputers(self, ctx: "CaseContext") -> list:
        """Build the imputers in the order they register.

        The entries are built in declaration order.

        Parameters
        ----------
        ctx : CaseContext
            The run's context.

        Returns
        -------
        list
            A :class:`Cascade` of the entries' imputers in ``CASCADE_ORDER`` (none if the
            case declares no entries), then each terminal imputer.
        """
        order = self.ordered()
        built = {e.id: e.build(ctx) for e in self.cascade}
        out = []
        if order:
            out.append(Cascade([built[e.id] for e in order], self.CASCADE_MAX_ITER))
        return out + list(self.terminal(ctx))


# EngineKnobs field -> the section's knob; one line each, in the record's order.
_ENGINE_KNOBS = {
    "p":                             "P_PROP",
    "sigma_a_cv_min":                "SIGMA_A_CV_MIN",
    "sigma_a_abs_floor":             "SIGMA_A_ABS_FLOOR",
    "sigma_c_cv_min":                "SIGMA_C_CV_MIN",
    "sigma_c_abs_floor":             "SIGMA_C_ABS_FLOOR",
    "prior_box_k":                   "PRIOR_BOX_K",
    "nodata_anchor_cv":              "NODATA_ANCHOR_CV",
    "nodata_anchor_exclude_sectors": "NODATA_ANCHOR_EXCLUDE",
    "pin_flat_prior_zeros":          "PIN_FLAT_PRIOR_ZEROS",
    "pin_exclude_sectors":           "PIN_EXCLUDE_SECTORS",
}
# The knobs a Stage 3 section declares: the engine's and the one ``run_const`` reads.
REQUIRED_CONST_KNOBS = (*_ENGINE_KNOBS.values(), "DIAG_PLOT")


@dataclass(frozen=True)
class ConstSection(Section):
    """The Stage 3 section (``python -m pysuto const``).

    The case's subclass declares every knob that ``run_const`` reads: ``P_PROP``,
    ``SIGMA_A_CV_MIN``, ``SIGMA_A_ABS_FLOOR``, ``SIGMA_C_CV_MIN``, ``SIGMA_C_ABS_FLOOR``,
    ``PRIOR_BOX_K``, ``NODATA_ANCHOR_CV``, ``NODATA_ANCHOR_EXCLUDE``,
    ``PIN_FLAT_PRIOR_ZEROS``, ``PIN_EXCLUDE_SECTORS`` and ``DIAG_PLOT``. A section that
    omits one raises ``ValueError`` when it is built, also after ``--set``;
    :meth:`engine_knobs` is the one place that maps them to the engine's
    ``EngineKnobs``, and no layer below the case has a
    default of its own. The const sidecar records the knobs (``Section.recorded``)
    beside the generic keys.

    Parameters
    ----------
    builders : callable
        ``builders(ctx)`` returns the constraint builders in registration order.
    nodata_anchor_exempt : callable, optional
        ``nodata_anchor_exempt(ctx)`` returns ``(mask, n)``: the per-edge exemption from
        the no-data σ anchor that ``ConstraintEngine`` takes (None keeps its sector rule)
        and the number of region-years it spares, recorded in the sidecar. None is
        ``(None, 0)``.
    extra_config : callable, optional
        ``extra_config(ctx)`` returns what the recorded knobs do not hold
        (``ctx.n_anchor_exempt`` is the exempt count); it wins on a shared key.
    diag_year : str, optional
        The year of the Stage 3 diagnostics; None means the first timestep.
    P_PROP : float, default 1.3
        The Lp exponent, recorded as ``p``.
    """
    builders:             Callable
    nodata_anchor_exempt: Optional[Callable] = None
    extra_config:         Optional[Callable] = None
    diag_year:            Optional[str] = None
    P_PROP:               float = 1.3
    RECORDS: ClassVar[Mapping[str, str]] = {"P_PROP": "p"}

    def __post_init__(self):
        missing = [k for k in REQUIRED_CONST_KNOBS if not hasattr(self, k)]
        if missing:
            raise ValueError(f"{type(self).__name__} declares no knob "
                             f"{', '.join(missing)}; a Stage 3 section declares them all")

    def engine_knobs(self) -> EngineKnobs:
        """Map this section's knob fields to the engine's knobs.

        Returns
        -------
        object
            The ``EngineKnobs`` of the engine, read from this section's fields.
        """
        return EngineKnobs(**{f: getattr(self, k) for f, k in _ENGINE_KNOBS.items()})


@dataclass(frozen=True)
class CaseSpec:
    """One case: its id, its accounting structure and its Stage 2 and Stage 3 sections.

    :func:`resolve_case` sets ``case_source`` and ``case_sha256``; a run records them in
    ``stage_config["case"]``. They are left out of equality, as provenance is not the
    case. A case built in Python has neither and records neither. :meth:`with_knobs`
    keeps them. Code that changes a resolved case structurally, with
    ``dataclasses.replace`` on builders, selectors or sections, must clear both
    (``replace(case, case_source=None, case_sha256=None)``), so that the run does not
    claim the unmodified file.

    Parameters
    ----------
    id : str
        The case id.
    acc_id : str
        Id of the accounting structure in the acc registry.
    imp : ImpSection
        The Stage 2 section.
    const : ConstSection
        The Stage 3 section.
    driver_knobs : mapping, optional
        ``{stage: {KNOB: value}}`` for the drivers of Stages 4 to 6 (stage ``"opt"`` or
        ``"psut"``): the case's values of the driver constants that differ from the
        driver's own. The driver applies them before ``--set``. An empty mapping leaves
        the drivers as they are.
    stage1 : callable, optional
        The case's Stage 1 hook, ``stage1(data_dir) -> {feed_id: feed_run_id}``, which
        writes the case's feeds into the feed registry of ``data_dir``. None is a case
        with no hook.
    case_source : str, optional
        Where the case came from: ``alias:<name>``, ``module:<dotted>`` or
        ``path:<abs>``.
    case_sha256 : str, optional
        The sha256 of the case module's source file.
    """
    id:           str
    acc_id:       str
    imp:          ImpSection
    const:        ConstSection
    driver_knobs: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    stage1:       Optional[Callable] = None
    case_source:  Optional[str] = field(default=None, compare=False)
    case_sha256:  Optional[str] = field(default=None, compare=False)

    def knob_defaults(self, stage: str) -> KnobSet:
        """Return the knob set of a stage before any override.

        This is the one stage-to-set lookup.

        Parameters
        ----------
        stage : str
            The stage name: ``"imp"``, ``"const"`` or a driver stage with knobs.

        Returns
        -------
        KnobSet
            The case's section for Stage 2 or 3, the defaults of its
            :class:`~pysuto.knobs.KnobSet` for Stages 4 to 6.

        Raises
        ------
        KeyError
            If the stage has no knobs.
        """
        if stage in ("imp", "const"):
            return getattr(self, stage)
        if stage not in STAGE_KNOB_SETS:
            raise KeyError(f"stage {stage!r} has no knobs; the stages with knobs are "
                           f"imp, const, {', '.join(STAGE_KNOB_SETS)}")
        return STAGE_KNOB_SETS[stage]()

    def knobs_for(self, stage: str,
                  overrides: Optional[Mapping[str, object]] = None) -> KnobSet:
        """Return the knobs a stage runs with on this case.

        This is the one place that writes the precedence: :meth:`knob_defaults`, then
        ``driver_knobs[stage]``, then ``overrides``, which win. Every value is checked
        against the type of the default.

        Parameters
        ----------
        stage : str
            The stage name.
        overrides : mapping, optional
            Knob name to value, as ``--set`` gives them.

        Returns
        -------
        KnobSet
            The resolved knobs.

        Raises
        ------
        KeyError
            If a name is no knob.
        TypeError
            If a value has the wrong type.
        """
        return self.knob_defaults(stage).with_knobs(
            {**self.case_knobs(stage), **(overrides or {})})

    def case_knobs(self, stage: str) -> dict:
        """Return the values this case sets for a stage in ``driver_knobs``.

        A run records them as ``stage_config["case_knobs"]``.

        Parameters
        ----------
        stage : str
            The stage name.

        Returns
        -------
        dict
            Knob name to value; empty if the case sets none.
        """
        return dict(self.driver_knobs.get(stage, {}))

    def with_knobs(self, stage: str, overrides: Mapping[str, object]) -> "CaseSpec":
        """Return this case with overrides replacing knob fields of one section.

        Parameters
        ----------
        stage : str
            The section to change.
        overrides : mapping
            Knob name to value.

        Returns
        -------
        CaseSpec
            The changed case.
        """
        return replace(self, **{stage: self.knobs_for(stage, overrides)})

    def ref(self) -> dict:
        """Return the case as a Stage 4 to 6 run records it (``stage_config["case"]``).

        Returns
        -------
        dict
            The id, the acc id and, for a resolved case, its source and the sha256 of its
            file.
        """
        ref = {"id": self.id, "acc_id": self.acc_id}
        if self.case_source is not None:
            ref.update(case_source=self.case_source, case_sha256=self.case_sha256)
        return ref

    def describe(self, stage: str) -> dict:
        """Return the case as a run of one stage records it (``stage_config["case"]``).

        Parameters
        ----------
        stage : str
            The stage whose section is described.

        Returns
        -------
        dict
            The case id, the acc id, the provenance of :meth:`ref` and that stage's
            section.
        """
        return {**self.ref(), stage: getattr(self, stage).describe()}


def check_case(sidecar: dict, case: CaseSpec) -> None:
    """Raise ``ValueError`` when the run of ``sidecar`` records another case than
    ``case``. A run made before the case id was recorded names none and passes."""
    recorded = (sidecar.get("stage_config", {}).get("case") or {}).get("id")
    if recorded is not None and recorded != case.id:
        raise ValueError(f"run {sidecar.get('run_id')!r} was made by case {recorded!r}, "
                         f"but this driver runs --case {case.id}")


# ======================================================================================
# Resolving a ``--case`` reference (#187)
# ======================================================================================
#: The bundled cases, name to module; the modules are imported at call time only. A case
#: of your own is not bundled: it is a file or a module the caller names (ADR 0047).
ALIASES = {"toy":           "pysuto.tutorial.toy",
           "toy_coproduct": "pysuto.tutorial.toy_coproduct"}


def _is_path(reference: str) -> bool:
    return reference.endswith(".py") or "/" in reference or os.sep in reference


def case_reference(reference: str, cwd: Optional[str] = None) -> str:
    """``reference`` as a step's child must receive it: a file path made absolute against
    ``cwd`` (default the working directory), an alias or a dotted module unchanged."""
    if _is_path(reference):
        return os.path.abspath(os.path.join(cwd or os.getcwd(), reference))
    return reference


def _load_file(path: str):
    if not os.path.isfile(path):
        raise ValueError(f"unknown case '{path}': read as a file path (it ends in .py or "
                         f"holds a path separator), and no such file exists")
    folder = os.path.dirname(path)
    if folder not in sys.path:      # as a script run by Python: siblings are importable
        sys.path.insert(0, folder)
    name = "_pysuto_case_" + hashlib.sha256(path.encode("utf-8")).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module      # dataclasses and pickling look the module up by name
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def resolve_case(reference: str) -> CaseSpec:
    """Return the ``CASE`` of the module a reference names, stamped with its origin.

    The returned case has ``case_source`` (``alias:<name>``, ``path:<abs>`` or
    ``module:<dotted>``) and ``case_sha256``, the sha256 of the module's source file.

    Parameters
    ----------
    reference : str
        A bundled alias (:data:`ALIASES`), a file path or a dotted module such as
        ``mylab.zinc``, found on ``sys.path``. A file path is a string that ends in
        ``.py`` or holds a path separator, relative to the working directory. Its folder
        goes first on ``sys.path`` if absent, before the file runs, so that the file can
        import the modules next to it.

    Returns
    -------
    CaseSpec
        The module's ``CASE``, with ``case_source`` and ``case_sha256`` set.

    Raises
    ------
    ValueError
        Nothing of that name is found (the message names the forms tried), or the module
        declares no ``CASE`` that is a :class:`CaseSpec`. An import error inside the
        module propagates.
    """
    if reference in ALIASES:
        module, source = importlib.import_module(ALIASES[reference]), f"alias:{reference}"
    elif _is_path(reference):
        path = os.path.abspath(reference)
        module, source = _load_file(path), f"path:{path}"
    else:
        try:
            module = importlib.import_module(reference)
        except ModuleNotFoundError as exc:
            if exc.name is None or not (reference == exc.name
                                        or reference.startswith(exc.name + ".")):
                raise                       # a dependency of the module is missing
            raise ValueError(
                f"unknown case {reference!r}: not a bundled alias "
                f"({', '.join(sorted(ALIASES))}), and no module of that name imports "
                f"({exc}); a file path ends in .py or holds a path separator") from exc
        source = f"module:{reference}"
    case = getattr(module, "CASE", None)
    if not isinstance(case, CaseSpec):
        raise ValueError(f"case {reference!r}: module {module.__name__} declares no "
                         f"CASE that is a CaseSpec")
    if not getattr(module, "__file__", None):
        raise ValueError(f"case {reference!r}: module {module.__name__} has no "
                         f"source file")
    return replace(case, case_source=source, case_sha256=sha256_file(module.__file__))


def add_case_arg(parser, default: Optional[str] = None) -> None:
    """Add ``--case <reference>`` to a driver's parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The driver's parser.
    default : str, optional
        The case the driver runs without the option. None makes the option required,
        which :func:`case_from_args` enforces (exit 2, listing the aliases).
    """
    parser.add_argument("--case", default=default, metavar="CASE",
                        help="Case: a bundled alias (" + ", ".join(sorted(ALIASES))
                             + "), a dotted module or a file path"
                             + (" (required)." if default is None
                                else f" (default {default})."))


def case_from_args(parser, args) -> CaseSpec:
    """Return the case that ``--case`` names.

    An unknown reference ends the driver through ``parser.error`` (exit 2, naming what
    was tried).

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The driver's parser, which reports the error.
    args : argparse.Namespace
        The parsed arguments, with ``case``.

    Returns
    -------
    CaseSpec
        The resolved case.
    """
    if args.case is None:
        parser.error("--case is required: a bundled alias (" + ", ".join(sorted(ALIASES))
                     + "), a dotted module or a file path")
    try:
        return resolve_case(args.case)
    except ValueError as exc:
        parser.error(str(exc))


@dataclass(frozen=True)
class Cascade:
    """The fixpoint group of a Stage 2 cascade (``ImputationEngine.register_cascade``).

    Parameters
    ----------
    imputers : list
        The imputers, in the order they run.
    max_iter : int
        The cap on the passes of the group.
    """
    imputers: list
    max_iter: int


@dataclass
class CaseContext:
    """What a case's selectors and builders read.

    :meth:`use_params` is how a Stage 2 entry reads a params file.

    Parameters
    ----------
    case : CaseSpec
        The case, with the run's knob overrides applied.
    acc : AccountingStructure
        The run's accounting structure.
    inputs : InputRegistries
        The run's input registries.
    data_dir : str
        The data root holding ``proc/`` and ``input/``.
    agg_result : AggregationResult
        Stage 2: the aggregation, imputed in place; Stage 3: the imp run.
    logger : logging.Logger
        The driver's logger.
    param_refs : list, optional
        The params entries the run records in ``parents.inputs.params``; builders append
        what they read.
    reports : dict, optional
        Name to DataFrame; the case's screens put their reports here and the Stage 2
        driver writes each to ``<run>/diag/<name>.csv``.
    n_anchor_exempt : int, default 0
        Stage 3: the region-years ``nodata_anchor_exempt`` spares.
    """
    case:       CaseSpec
    acc:        AccountingStructure
    inputs:     InputRegistries
    data_dir:   str
    agg_result: AggregationResult
    logger:     logging.Logger
    param_refs: list = field(default_factory=list)
    reports:    dict = field(default_factory=dict)
    n_anchor_exempt: int = 0

    def use_params(self, params_id: str) -> str:
        """Return the path of a registered params CSV and record the entry once.

        Parameters
        ----------
        params_id : str
            Id of the params family.

        Returns
        -------
        str
            The path of the registered ``params.csv``; the entry is in ``param_refs``.
        """
        entry = self.inputs.params.entry(params_id)
        if entry not in self.param_refs:
            self.param_refs.append(entry)
        return str(self.inputs.params.resolve(params_id) / "params.csv")
