"""test_knobset.py — one KnobSet per stage (#260).

``CaseSpec.knobs_for`` is the one place a stage's knobs are resolved: the defaults of its
:class:`~pysuto.knobs.KnobSet`, the case's ``driver_knobs``, then the overrides. The tests
cross that interface on the toy case and pin the defaults, so that a changed default is a
visible change (CLAUDE.md: changing a knob is a measured change).
"""
from __future__ import annotations

import os
from dataclasses import replace

import pytest

from pysuto.knobs import STAGE_KNOB_SETS, KnobSet, OptKnobs, PsutKnobs, UncpropKnobs
from pysuto.tutorial import toy

OPT_DEFAULTS = {
    "TIMESTEPS": None, "FEASIBILITY_CHECK": "all", "MAX_ITER": 2000,
    "TOL_FEAS": 1e-8, "TOL_GAP_REL": 1e-8, "TOL_GAP_ABS": 1e-8,
    "REDUCED_TOL_FEAS": 1e-6, "REDUCED_TOL_GAP_REL": 1e-4, "REDUCED_TOL_GAP_ABS": 10.0,
    "N_WORKERS": os.cpu_count() or 1, "DIRECT_SOLVE_METHOD": "faer",
    "QP_VARIABLES": "defects",
}


def test_the_defaults_of_stages_4_to_6_are_the_constants_they_replace():
    assert OptKnobs().knobs() == OPT_DEFAULTS
    assert list(OptKnobs().knobs()) == list(OPT_DEFAULTS)           # declaration order
    assert UncpropKnobs().knobs() == {"ALPHA": 0.05, "BIND_TOL": 1e-6, "RANK_TOL": 1e-10,
                                      "EXCLUDE_SCALE_TOTALS": False}
    assert PsutKnobs().knobs() == {"PRIMARY": None}
    assert set(STAGE_KNOB_SETS) == {"opt", "uncprop", "psut"}


def test_the_sections_and_the_stage_sets_share_one_base_class():
    for stage in ("imp", "const", "opt", "uncprop", "psut"):
        assert isinstance(toy.CASE.knobs_for(stage), KnobSet)


def test_the_case_replaces_a_default_and_the_overrides_replace_the_case():
    assert toy.CASE.driver_knobs["opt"] == {"QP_VARIABLES": "flows"}
    assert toy.CASE.knobs_for("opt").QP_VARIABLES == "flows"
    assert toy.CASE.knobs_for("opt").MAX_ITER == 2000
    got = toy.CASE.knobs_for("opt", {"QP_VARIABLES": "defects", "MAX_ITER": 5})
    assert (got.QP_VARIABLES, got.MAX_ITER) == ("defects", 5)
    assert toy.CASE.knobs_for("uncprop", {"ALPHA": 0.1}).ALPHA == 0.1


def test_a_section_takes_its_overrides_like_a_stage_set():
    assert toy.CASE.knobs_for("const", {"NODATA_ANCHOR_CV": 0.02}).NODATA_ANCHOR_CV == 0.02
    assert toy.CASE.knobs_for("const") == toy.CASE.const


@pytest.mark.parametrize("stage, name, value, error", [
    ("opt", "NOT_A_KNOB", 1, KeyError),
    ("opt", "QP_VARIABLES", 3, TypeError),
    ("uncprop", "ALPHA", "x", TypeError),
    ("uncprop", "EXCLUDE_SCALE_TOTALS", 1, TypeError),
    ("psut", "PRIMAR", "CC", KeyError),
    ("imp", "NOT_A_KNOB", 1, KeyError),
])
def test_a_wrong_name_or_type_is_refused_naming_the_knob(stage, name, value, error):
    with pytest.raises(error, match=name):
        toy.CASE.knobs_for(stage, {name: value})


def test_the_check_is_against_the_default_s_type_even_when_the_case_sets_the_knob():
    case = replace(toy.CASE, driver_knobs={"opt": {"MAX_ITER": None}})
    assert case.knobs_for("opt").MAX_ITER is None
    with pytest.raises(TypeError, match="MAX_ITER"):
        case.knobs_for("opt", {"MAX_ITER": "x"})


def test_a_stage_without_knobs_is_refused():
    with pytest.raises(KeyError, match="no knobs"):
        toy.CASE.knobs_for("feed")


def test_a_case_names_only_knobs_of_its_stage_in_driver_knobs():
    case = replace(toy.CASE, driver_knobs={"opt": {"ALPHA": 0.1}})
    with pytest.raises(KeyError, match="ALPHA"):
        case.knobs_for("opt")


def test_stage_4_records_every_knob_under_its_lower_case_name():
    rec = OptKnobs().recorded()
    assert set(rec) == {k.lower() for k in OPT_DEFAULTS}
    assert rec["timesteps"] is None and rec["tol_gap_abs"] == 1e-8
    assert UncpropKnobs().recorded()["exclude_scale_totals"] is False
    assert OptKnobs(TIMESTEPS=("2020",)).recorded()["timesteps"] == ["2020"]
