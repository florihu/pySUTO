"""test_generic_drivers.py — the parts of the stage commands' tests that read the copper
application (#124, #244): the copper case and its ``driver_knobs``. The toy chain through
the subcommands is ``tests/test_step_commands.py``.
"""
from __future__ import annotations

import pytest

from copper_case import copper
from pysuto.case import ALIASES, CaseSpec, check_case, resolve_case
from pysuto.tutorial import toy


def test_an_unknown_case_raises_listing_the_known_ones():
    with pytest.raises(ValueError, match="'nope'.*toy"):
        resolve_case("nope")
    assert {"toy", "toy_coproduct"} <= set(ALIASES) and "copper" not in ALIASES
    assert isinstance(resolve_case("toy"), CaseSpec) and resolve_case(copper.__file__).id == "copper"


def test_a_run_of_another_case_is_refused():
    sidecar = {"run_id": "const_x", "stage_config": {"case": {"id": "copper"}}}
    with pytest.raises(ValueError, match="made by case 'copper'.*--case toy"):
        check_case(sidecar, toy.CASE)
    check_case({"run_id": "old", "stage_config": {}}, toy.CASE)        # no record: passes
    check_case(sidecar, copper.CASE)


class _Stop(Exception):
    pass


def test_copper_s_psut_primary_resolves_to_cc_through_driver_knobs(monkeypatch, tmp_path):
    """One resolution point: ``stages.run_psut`` applies the case's ``driver_knobs``, so
    the library call, the step's ``run`` and the command line (which passes
    ``--primary`` None) agree."""
    from pysuto.steps import find_step
    seen = {}

    class _Registry:
        def __init__(self, *a, **k): pass
        def load_sidecar(self, run_id): return {"run_id": run_id}

    def _from_opt_run(*a, **k):
        seen["primary"] = k["primary"]
        raise _Stop

    from pysuto import stages
    monkeypatch.setattr(stages, "OptimRunRegistry", _Registry)
    monkeypatch.setattr(stages.PSUT, "from_opt_run", staticmethod(_from_opt_run))
    monkeypatch.chdir(tmp_path)
    for options, expected in (({}, "CC"), ({"primary": "Mass"}, "Mass")):
        with pytest.raises(_Stop):
            find_step("psut").run(copper.CASE, "opt_x", "", data_dir=str(tmp_path), **options)
        assert seen["primary"] == expected
    with pytest.raises(_Stop):                    # a case without the knob: the content valuation
        find_step("psut").run(toy.CASE, "opt_x", "", data_dir=str(tmp_path))
    assert seen["primary"] is None


def test_driver_knobs_are_checked_by_the_knob_protocol():
    from dataclasses import replace
    knobs = ("PRIMARY",)
    ns = {"PRIMARY": None}
    assert copper.CASE.driver_knobs_for("psut", knobs, ns) == {"PRIMARY": "CC"}
    misspelt = replace(toy.CASE, driver_knobs={"psut": {"PRIMARI": "CC"}})
    with pytest.raises(KeyError, match="PRIMARI"):
        misspelt.driver_knobs_for("psut", knobs, ns)
    opt_ns = {"QP_VARIABLES": "defects"}
    wrong = replace(toy.CASE, driver_knobs={"opt": {"QP_VARIABLES": 3}})
    with pytest.raises(TypeError, match="QP_VARIABLES"):
        wrong.driver_knobs_for("opt", ("QP_VARIABLES",), opt_ns)
