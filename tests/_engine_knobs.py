"""_engine_knobs.py
==================
The engine knobs the tests run with: one place that spells them, so that a test builds a
``ConstraintEngine`` or a Stage 3 section without repeating the ten of them."""

from __future__ import annotations

from dataclasses import dataclass
from pysuto.constraints.engine import EngineKnobs

_DEFAULTS = dict(p=1.3, sigma_a_cv_min=0.05, sigma_a_abs_floor=1e-6,
                 sigma_c_cv_min=0.05, sigma_c_abs_floor=1e-3, prior_box_k=None,
                 nodata_anchor_cv=0.3, nodata_anchor_exclude_sectors=(),
                 pin_flat_prior_zeros=False, pin_exclude_sectors=())


def engine_knobs(**overrides) -> EngineKnobs:
    """An :class:`EngineKnobs` with the tests' values, ``overrides`` replacing some."""
    return EngineKnobs(**{**_DEFAULTS, **overrides})


def _fields_class():
    """``EngineKnobFields``: the UPPER_CASE fields of :data:`_DEFAULTS`, from the one
    table of the values, plus ``DIAG_PLOT``."""
    from pysuto.case import _ENGINE_KNOBS
    ns = {"__annotations__": {}}
    for field_name, knob in _ENGINE_KNOBS.items():
        ns[knob] = _DEFAULTS[field_name]
        ns["__annotations__"][knob] = object
    ns["DIAG_PLOT"] = False
    ns["__annotations__"]["DIAG_PLOT"] = bool
    ns["__doc__"] = ("The UPPER_CASE fields a Stage 3 test section declares: mix it "
                     "before ``ConstSection``; the values are the tests' "
                     "(:func:`engine_knobs`).")
    return dataclass(frozen=True)(type("EngineKnobFields", (), ns))


EngineKnobFields = _fields_class()
