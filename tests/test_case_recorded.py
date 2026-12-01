"""test_case_recorded.py
=====================
The knob values a stage records in its sidecar's ``stage_config`` derive from the
case's section fields (``Section.recorded``) plus the case's ``extra_config`` hook
(``Section.stage_config``); the toy's keys are those below, and every other knob of its
sections is recorded beside them.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from _engine_knobs import EngineKnobFields
from pysuto.case import ConstSection, ImpSection
from pysuto.tutorial import toy, toy_coproduct

TOY_IMP = {
    "q": 3.0, "alpha_min": 0.05, "cascade_order": ["trade", "network", "conc"],
    "cascade_max_iter": 10, "network_cv_cap": 1.5, "flat_sigma_high": 1000000.0,
    "stock_sectors": ["Stock"],
    "time": {"window": 3, "min_obs": 2, "gap_inflation": 1.05, "method": "linear",
             "interpolate_only": True},
}
ENGINE_RECORDED = {      # what EngineKnobFields records beside the generic keys
    "sigma_a_cv_min": 0.05, "sigma_a_abs_floor": 1e-6, "sigma_c_cv_min": 0.05,
    "sigma_c_abs_floor": 1e-3, "prior_box_k": None, "nodata_anchor_cv": 0.3,
    "nodata_anchor_exclude": [], "pin_flat_prior_zeros": False,
    "pin_exclude_sectors": [], "diag_plot": False,
}
TOY_CONST = {
    "sigma_a_cv_min": 0.001, "sigma_a_abs_floor": 1e-06, "sigma_c_cv_min": 0.01,
    "sigma_c_abs_floor": 0.001, "nodata_anchor_cv": 0.05, "nodata_anchor_exclude": [],
    "ratio_sigma_rel_floor": 0.02, "ratio_scale_abs_floor": 1.0,
    "massbal_mask": "massbal_scope", "stripping_ratio_hard": True, "hard_bands": False,
}


def _ctx(case, n_anchor_exempt=7):
    return SimpleNamespace(case=case, n_anchor_exempt=n_anchor_exempt)


def _toy_imp_added(sec):
    return {"p": sec.P_PROP, "min_flow_kt": sec.MIN_FLOW_KT}


def _toy_const_added(sec):
    return {"p": sec.P_PROP, "prior_box_k": sec.PRIOR_BOX_K,
            "pin_flat_prior_zeros": sec.PIN_FLAT_PRIOR_ZEROS,
            "pin_exclude_sectors": list(sec.PIN_EXCLUDE_SECTORS),
            "diag_plot": sec.DIAG_PLOT}


def test_the_toy_records_the_knobs_its_hooks_returned_and_every_other_knob():
    case = toy.CASE
    ctx = _ctx(case)
    assert case.imp.stage_config(ctx) == {**TOY_IMP, **_toy_imp_added(case.imp)}
    assert case.const.stage_config(ctx) == {**TOY_CONST, **_toy_const_added(case.const)}


def test_the_coproduct_toy_records_what_the_toy_does():
    case = toy_coproduct.CASE
    ctx = _ctx(case)
    assert case.imp.stage_config(ctx) == {**TOY_IMP, **_toy_imp_added(case.imp)}
    assert case.const.stage_config(ctx) == {**TOY_CONST, **_toy_const_added(case.const)}


def test_a_new_knob_is_recorded_under_its_lower_case_name():
    @dataclass(frozen=True)
    class Imp(ImpSection):
        NEW_KNOB: tuple = ("a",)

    rec = Imp(cascade=(), terminal=lambda c: []).recorded()
    assert rec == {"p": 1.3, "q": 3.0, "alpha_min": 0.05, "cascade_order": [],
                   "cascade_max_iter": 10, "min_flow_kt": 0.01, "new_knob": ["a"]}


def test_a_renamed_knob_nests():
    @dataclass(frozen=True)
    class Const(EngineKnobFields, ConstSection):
        A: int = 1
        B: int = 2
        RECORDS = {"A": "grp.a", "B": "grp.b"}

    assert Const(builders=None).recorded() == {**ENGINE_RECORDED, "p": 1.3, "grp": {"a": 1, "b": 2}}


def test_a_records_name_that_is_no_knob_raises():
    @dataclass(frozen=True)
    class Const(EngineKnobFields, ConstSection):
        RECORDS = {"TYPO": "a"}

    with pytest.raises(ValueError, match="TYPO"):
        Const(builders=None).recorded()


def test_two_knobs_that_record_as_one_key_raise():
    @dataclass(frozen=True)
    class Const(EngineKnobFields, ConstSection):
        A: int = 1
        RECORDS = {"A": "p"}

    with pytest.raises(ValueError, match="both record as 'p'"):
        Const(builders=None).recorded()


def test_the_extra_config_hook_wins_on_a_shared_key():
    @dataclass(frozen=True)
    class Const(EngineKnobFields, ConstSection):
        A: int = 1

    sec = Const(builders=None, extra_config=lambda ctx: {"a": 2, "b": ctx})
    assert sec.stage_config("x") == {**ENGINE_RECORDED, "p": 1.3, "a": 2, "b": "x"}
