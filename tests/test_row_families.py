"""
test_row_families.py
====================
The rows of the sum, soft-ratio and ratio-bound families (ADR 0011): their row order and
their per-year ``c`` / ``σ_c``. The engine is the interface; the pins hold for every
builder interface that yields the same rows.
"""

from __future__ import annotations

import csv
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

sys.path.insert(0, str(Path(__file__).parent))

from test_constraints import _make_toy_acc, _make_toy_agg_result  # noqa: E402

from _engine_knobs import engine_knobs
from pysuto.constraints import (  # noqa: E402
    BOUND_C_INACTIVE, SIGMA_C_INACTIVE, BaseConstraintBuilder, ConstraintBlock,
    ConstraintEngine, MassBalanceBuilder, RatioBoundBuilder, RatioConstraintBuilder,
    SumConstraintBuilder,
)
from pysuto.constraints.activation import rows_at  # noqa: E402
from pysuto.constraints.emit import emit  # noqa: E402
from pysuto.relation.relation import Relation  # noqa: E402

YEARS = ["2020", "2021"]
ANCHOR_CV = 0.05
RATIO_R, RATIO_SD = 0.5, 0.05          # the wildcard params file
REL_FLOOR, ABS_FLOOR = 0.02, 1.0


def _params_csv(tmp_path, name, bl="", bu=""):
    """One concentration row over every year, ratio r = 0.5 with sd 0.05, and the band
    ``[bl, bu]`` in value_min / value_max."""
    path = tmp_path / name
    cols = ["param_id", "param_type",
            "a_sector_from", "a_entity_from", "a_region_from",
            "a_sector_to", "a_entity_to", "a_region_to", "a_time", "a_valuation",
            "b_sector_from", "b_entity_from", "b_region_from",
            "b_sector_to", "b_entity_to", "b_region_to", "b_time", "b_valuation",
            "value_nominal", "unc_type", "value_sd", "value_min", "value_max",
            "bound_lower", "bound_upper"]
    row = {"param_type": "concentration", "param_id": "test",
           "a_sector_from": "Mining", "a_entity_from": "Process", "a_region_from": "A",
           "a_sector_to": "Ore", "a_entity_to": "Flow", "a_region_to": "A",
           "a_time": "*", "a_valuation": "Mass",
           "b_sector_from": "Ore", "b_entity_from": "Flow", "b_region_from": "A",
           "b_sector_to": "Mining", "b_entity_to": "Process", "b_region_to": "A",
           "b_time": "same", "b_valuation": "same",
           "value_nominal": str(RATIO_R), "unc_type": "sd", "value_sd": str(RATIO_SD),
           "value_min": str(bl), "value_max": str(bu),
           "bound_lower": "", "bound_upper": ""}
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow(row)
    return str(path)


@pytest.fixture
def run(tmp_path):
    """One engine run: supply anchors, a soft ratio and a ratio band, in that order."""
    acc = _make_toy_acc()
    agg = _make_toy_agg_result(acc)
    csv = _params_csv
    eng = ConstraintEngine(acc, storage_dir=str(tmp_path / "const"), knobs=engine_knobs(sigma_a_cv_min=0.0, sigma_a_abs_floor=0.0, sigma_c_cv_min=0.0, sigma_c_abs_floor=0.0, nodata_anchor_cv=0.0))
    eng.register(SumConstraintBuilder.from_mask_anchor(
        acc, "supply", agg.f_agg, sigma_cv=ANCHOR_CV))
    eng.register(RatioConstraintBuilder.from_csv(
        csv(tmp_path, "soft.csv"), acc, sigma_rel_floor=REL_FLOOR,
        scale_abs_floor=ABS_FLOOR))
    eng.register(RatioBoundBuilder.from_csv(
        csv(tmp_path, "band.csv", bl=0.1, bu=2.0), acc, kind="conc"))
    return eng.run(agg, YEARS, persist=False), agg.f_agg


def test_rows_come_in_builder_order_and_per_group_order(run):
    cr, _ = run
    ratio = "ratio_test_Ore.A-Mining.A_Mining.A-Ore.A_Mass_Mass"
    assert list(cr.row_meta["constraint_id"]) == [
        "sum_anchor_A_Mass_2020", "sum_anchor_A_Mass_2021",
        "sum_anchor_B_Mass_2020", "sum_anchor_B_Mass_2021",
        f"{ratio}_2020", f"{ratio}_2021",
        f"{ratio}_upper_2020", f"{ratio}_lower_2020",
        f"{ratio}_upper_2021", f"{ratio}_lower_2021",
    ]
    meta = cr.row_meta
    assert list(meta["is_hard"]) == [False] * 6 + [True] * 4
    assert list(meta["sense"]) == ["eq"] * 6 + ["le"] * 4
    assert list(meta["bound_dir"][6:]) == ["upper", "lower"] * 2
    assert set(meta["ratio_kind"][6:]) == {"conc"}


def test_c_and_sigma_c_per_year(run):
    cr, f = run
    # anchor rows: A = edge 0 / 5 and B = edge 1 / 6, c = the prior's group sum
    for t, active in (("2020", (0, 2)), ("2021", (1, 3))):
        td = cr.timestep_data[t]
        c, sc = td["c"], td["sigma_c"]
        edges = {0: 0, 1: 5, 2: 1, 3: 6}
        for row in range(4):
            if row in active:
                assert_array_equal(c[row], f[edges[row]])
                assert_array_equal(sc[row], ANCHOR_CV * abs(f[edges[row]]))
            else:
                assert_array_equal([c[row], sc[row]], [0.0, SIGMA_C_INACTIVE])
        # soft ratio rows: σ_r · max(Σ|num|, |r|·Σ|den|, floor) in year, sentinel off year
        sigma_r = max(RATIO_SD / RATIO_R, REL_FLOOR)
        e_num, e_den = (2, 0) if t == "2020" else (7, 5)
        want = sigma_r * max(abs(f[e_num]), RATIO_R * abs(f[e_den]), ABS_FLOOR)
        on, off = (4, 5) if t == "2020" else (5, 4)
        assert sc[on] == pytest.approx(want, rel=1e-12)
        assert_array_equal(sc[off], SIGMA_C_INACTIVE)
        assert_array_equal(c[4:6], [0.0, 0.0])
        # band rows: c = 0 in year, BOUND_C_INACTIVE off year; σ_c stays 0
        band_on = [6, 7] if t == "2020" else [8, 9]
        band_off = [8, 9] if t == "2020" else [6, 7]
        assert_array_equal(c[band_on], [0.0, 0.0])
        assert_array_equal(c[band_off], [BOUND_C_INACTIVE] * 2)
        assert_array_equal(sc[6:], np.zeros(4))


def test_hard_equality_rows_stay_active_in_every_year(tmp_path):
    acc = _make_toy_acc()
    eng = ConstraintEngine(acc, storage_dir=str(tmp_path / "const"), knobs=engine_knobs(sigma_a_cv_min=0.0, sigma_a_abs_floor=0.0, sigma_c_cv_min=0.0, sigma_c_abs_floor=0.0, nodata_anchor_cv=0.0))
    eng.register(MassBalanceBuilder())
    cr = eng.run(_make_toy_agg_result(acc), YEARS, persist=False)
    for t in YEARS:
        assert_array_equal(cr.timestep_data[t]["c"], 0.0)
        assert_array_equal(cr.timestep_data[t]["sigma_c"], 0.0)


# ---------------------------------------------------------------------------
# The gate: what it refuses
# ---------------------------------------------------------------------------

def _rel(time="2020", hard=False, sense="eq", sigma=1.0):
    return Relation(
        edges=np.array([0], dtype=np.int64), coefficients=np.array([1.0]),
        type="sum", variant="x", specs=("a",), time=time, valuation="Mass",
        sense=sense, hard=hard, sigma=sigma)


def test_a_gated_row_without_a_time_raises_at_emit():
    with pytest.raises(ValueError, match="needs a time"):
        emit([_rel(time=None)], n_edges=4, gated=True)


def test_a_sum_row_without_a_time_stays_active_in_every_year(tmp_path):
    """A wildcard-time CSV row has no year; the per-year partition rejects it, and until
    then it is active in every year (sum family only)."""
    acc = _make_toy_acc()
    path = tmp_path / "sum.csv"
    path.write_text(
        "constraint_id,sector_from,entity_from,region_from,sector_to,entity_to,"
        "region_to,time,valuation,coefficient,c_k,sigma_ck_mode,sigma_ck_value\n"
        "wild,Mining,Process,A,Ore,Flow,A,*,Mass,1.0,3,sd,5.0\n")
    block = SumConstraintBuilder.from_csv(str(path), acc).build(acc)
    assert block.row_meta["time"].isna().all() and not block.gated.any()
    for t in YEARS:
        c, sigma_c = rows_at(block, t, np.zeros(acc.n_edges), np.zeros(acc.n_edges))
        assert_array_equal([c[0], sigma_c[0]], [3.0, 5.0])


def test_rows_at_refuses_a_gated_row_it_cannot_switch_off():
    block = emit([_rel(hard=True, sense="eq")], n_edges=4)
    block = dataclasses.replace(block, gated=np.array([True]))
    with pytest.raises(ValueError, match="soft eq or a hard le"):
        rows_at(block, "2021", np.zeros(4), np.zeros(4))


def test_rows_at_refuses_a_gated_row_without_a_time():
    block = dataclasses.replace(emit([_rel(time=None)], n_edges=4),
                                gated=np.array([True]))
    with pytest.raises(ValueError, match="needs a time"):
        rows_at(block, "2021", np.zeros(4), np.zeros(4))


def test_a_prior_of_an_unknown_mode_raises():
    from pysuto.constraints.sum import _Prior
    prior = _Prior("sdd", np.array([0], dtype=np.int64), 0.1)
    with pytest.raises(ValueError, match="sdd"):
        SumConstraintBuilder([_rel()], {0: prior})


@pytest.mark.parametrize("old", ["build_static", "build_dynamic"])
def test_a_builder_with_an_old_method_fails_loudly(old):
    with pytest.raises(TypeError, match="build"):
        type("OldBuilder", (BaseConstraintBuilder,),
             {old: lambda self, *a: ConstraintBlock, "build": lambda self, acc: None})
