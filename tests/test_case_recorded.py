"""test_case_recorded.py
=====================
The knob values a stage records in its sidecar's ``stage_config`` derive from the
case's section fields (``Section.recorded``) plus the case's ``extra_config`` hook; the
expected dicts below are the ones the cases' hand-written hooks returned before.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from pysuto.case import ConstSection, ImpSection
from pysuto.tutorial import toy, toy_coproduct

TOY_IMP = {
    "q": 3.0, "alpha_min": 0.05, "cascade_order": ["trade", "network", "conc"],
    "cascade_max_iter": 10, "network_cv_cap": 1.5, "flat_sigma_high": 1000000.0,
    "stock_sectors": ["Stock"],
    "time": {"window": 3, "min_obs": 2, "gap_inflation": 1.05, "method": "linear",
             "interpolate_only": True},
}
TOY_CONST = {
    "sigma_a_cv_min": 0.001, "sigma_a_abs_floor": 1e-06, "sigma_c_cv_min": 0.01,
    "sigma_c_abs_floor": 0.001, "nodata_anchor_cv": 0.05, "nodata_anchor_exclude": [],
    "ratio_sigma_rel_floor": 0.02, "ratio_scale_abs_floor": 1.0,
    "massbal_mask": "massbal_scope", "stripping_ratio_hard": True, "hard_bands": False,
}


def _derived(section, ctx):
    out = section.recorded()
    out.update(section.extra_config(ctx))
    return out


def _ctx(case, n_anchor_exempt=7):
    return SimpleNamespace(case=case, n_anchor_exempt=n_anchor_exempt)


TOY_IMP_ADDED = {"p": 1.3, "min_flow_kt": 0.01}
TOY_CONST_ADDED = {"p": 1.3, "prior_box_k": None, "pin_flat_prior_zeros": False,
                   "pin_exclude_sectors": [], "diag_plot": False}


def test_the_toy_records_the_knobs_its_hooks_returned_and_every_other_knob():
    ctx = _ctx(toy.CASE)
    assert _derived(toy.CASE.imp, ctx) == {**TOY_IMP, **TOY_IMP_ADDED}
    assert _derived(toy.CASE.const, ctx) == {**TOY_CONST, **TOY_CONST_ADDED}


def test_the_coproduct_toy_records_what_the_toy_does():
    ctx = _ctx(toy_coproduct.CASE)
    assert _derived(toy_coproduct.CASE.imp, ctx) == {**TOY_IMP, **TOY_IMP_ADDED}
    assert _derived(toy_coproduct.CASE.const, ctx) == {**TOY_CONST, **TOY_CONST_ADDED}


def test_a_new_knob_is_recorded_under_its_lower_case_name():
    @dataclass(frozen=True)
    class Imp(ImpSection):
        P_PROP: float = 1.3
        NEW_KNOB: tuple = ("a",)

    rec = Imp(cascade=(), terminal=lambda c: []).recorded()
    assert rec == {"p_prop": 1.3, "cascade_order": [], "cascade_max_iter": 10,
                   "min_flow_kt": 0.01, "new_knob": ["a"]}


def test_a_renamed_knob_nests():
    @dataclass(frozen=True)
    class Const(ConstSection):
        P_PROP: float = 1.3
        A: int = 1
        B: int = 2
        RECORDS = {"A": "grp.a", "B": "grp.b"}

    assert Const(builders=None).recorded() == {"p_prop": 1.3, "grp": {"a": 1, "b": 2}}


def test_a_records_name_that_is_no_knob_raises():
    @dataclass(frozen=True)
    class Const(ConstSection):
        A: int = 1
        RECORDS = {"TYPO": "a"}

    with pytest.raises(ValueError, match="TYPO"):
        Const(builders=None).recorded()
