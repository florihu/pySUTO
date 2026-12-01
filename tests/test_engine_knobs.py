"""test_engine_knobs.py
======================
The Stage 3 knobs record: a case's section builds it, the engine takes it, and nothing
has a default of its own."""

from __future__ import annotations

from dataclasses import dataclass, fields

import pytest

from _engine_knobs import EngineKnobFields, engine_knobs
from pysuto.case import ConstSection
from pysuto.constraints import ConstraintEngine
from pysuto.constraints.engine import EngineKnobs
from pysuto.tutorial import toy


@dataclass(frozen=True)
class _Const(EngineKnobFields, ConstSection):
    pass


def test_no_engine_knob_has_a_default():
    from dataclasses import MISSING
    assert all(f.default is MISSING and f.default_factory is MISSING
               for f in fields(EngineKnobs))


def test_the_engine_takes_the_record_and_has_no_other_knob():
    with pytest.raises(TypeError):
        ConstraintEngine(None, "x")
    with pytest.raises(TypeError):
        ConstraintEngine(None, "x", sigma_a_cv_min=0.1)


def test_the_section_builds_the_record_from_its_fields():
    sec = _Const(builders=None, SIGMA_C_ABS_FLOOR=0.5, NODATA_ANCHOR_EXCLUDE=("Ore",))
    k = sec.engine_knobs()
    assert (k.p, k.sigma_c_abs_floor, k.nodata_anchor_exclude_sectors) == (1.3, 0.5, ("Ore",))
    assert k == engine_knobs(sigma_c_abs_floor=0.5, nodata_anchor_exclude_sectors=("Ore",))


def test_an_override_reaches_the_record():
    sec = _Const(builders=None).with_knobs({"PRIOR_BOX_K": 2.5, "P_PROP": 1.5})
    assert (sec.engine_knobs().prior_box_k, sec.engine_knobs().p) == (2.5, 1.5)


def test_a_section_that_omits_a_knob_fails_at_construction():
    @dataclass(frozen=True)
    class Short(ConstSection):
        SIGMA_A_CV_MIN: float = 0.1

    with pytest.raises(ValueError, match="SIGMA_C_CV_MIN"):
        Short(builders=None)


def test_the_toy_section_builds_its_record():
    assert toy.CASE.const.engine_knobs().nodata_anchor_cv == 0.05


def test_the_knob_map_names_every_engine_field_once_in_order():
    from pysuto.case import _ENGINE_KNOBS, REQUIRED_CONST_KNOBS
    assert list(_ENGINE_KNOBS) == [f.name for f in fields(EngineKnobs)]
    assert len(set(_ENGINE_KNOBS.values())) == len(_ENGINE_KNOBS)
    assert REQUIRED_CONST_KNOBS == (*_ENGINE_KNOBS.values(), "DIAG_PLOT")
