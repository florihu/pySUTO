"""_engine_knobs.py
==================
The engine knobs the tests run with: one place that spells them, so that a test builds a
``ConstraintEngine`` or a Stage 3 section without repeating the ten of them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from pysuto.constraints.engine import EngineKnobs

_DEFAULTS = dict(p=1.3, sigma_a_cv_min=0.05, sigma_a_abs_floor=1e-6,
                 sigma_c_cv_min=0.05, sigma_c_abs_floor=1e-3, prior_box_k=None,
                 nodata_anchor_cv=0.3, nodata_anchor_exclude_sectors=(),
                 pin_flat_prior_zeros=False, pin_exclude_sectors=())


def engine_knobs(**overrides) -> EngineKnobs:
    """An :class:`EngineKnobs` with the tests' values, ``overrides`` replacing some."""
    return EngineKnobs(**{**_DEFAULTS, **overrides})


@dataclass(frozen=True)
class EngineKnobFields:
    """The UPPER_CASE fields a Stage 3 test section declares: mix it before
    ``ConstSection``; the values are the tests' (:func:`engine_knobs`)."""

    P_PROP:                float = 1.3
    SIGMA_A_CV_MIN:        float = 0.05
    SIGMA_A_ABS_FLOOR:     float = 1e-6
    SIGMA_C_CV_MIN:        float = 0.05
    SIGMA_C_ABS_FLOOR:     float = 1e-3
    PRIOR_BOX_K:           Optional[float] = None
    NODATA_ANCHOR_CV:      float = 0.3
    NODATA_ANCHOR_EXCLUDE: tuple = ()
    PIN_FLAT_PRIOR_ZEROS:  bool = False
    PIN_EXCLUDE_SECTORS:   tuple = ()
    DIAG_PLOT:             bool = False
