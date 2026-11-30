"""
test_row_families.py
====================
The rows of the sum, soft-ratio and ratio-bound families (#252): their row order and
their per-year ``c`` / ``σ_c``. The engine is the interface; the pins hold for every
builder interface that yields the same rows.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import test_constraints as tc  # noqa: E402
from test_constraints import _make_toy_acc, _make_toy_agg_result  # noqa: E402

from pysuto.constraints import (  # noqa: E402
    BOUND_C_INACTIVE, SIGMA_C_INACTIVE, ConstraintEngine, MassBalanceBuilder,
    RatioBoundBuilder, RatioConstraintBuilder, SumConstraintBuilder,
)

YEARS = ["2020", "2021"]
ANCHOR_CV = 0.05
RATIO_R, RATIO_SD = 0.5, 0.05          # the wildcard params file
REL_FLOOR, ABS_FLOOR = 0.02, 1.0


@pytest.fixture
def run(tmp_path):
    """One engine run: supply anchors, a soft ratio and a ratio band, in that order."""
    acc = _make_toy_acc()
    agg = _make_toy_agg_result(acc)
    csv = tc.TestRatioPerTimestepDeactivation()._write_wildcard_params_csv
    eng = ConstraintEngine(
        acc, storage_dir=str(tmp_path / "const"), sigma_a_cv_min=0.0,
        sigma_a_abs_floor=0.0, sigma_c_cv_min=0.0, sigma_c_abs_floor=0.0,
        nodata_anchor_cv=0.0)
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
                assert c[row] == f[edges[row]]
                assert sc[row] == ANCHOR_CV * abs(f[edges[row]])
            else:
                assert c[row] == 0.0 and sc[row] == SIGMA_C_INACTIVE
        # soft ratio rows: σ_r · max(Σ|num|, |r|·Σ|den|, floor) in year, sentinel off year
        sigma_r = max(RATIO_SD / RATIO_R, REL_FLOOR)
        e_num, e_den = (2, 0) if t == "2020" else (7, 5)
        want = sigma_r * max(abs(f[e_num]), RATIO_R * abs(f[e_den]), ABS_FLOOR)
        on, off = (4, 5) if t == "2020" else (5, 4)
        assert sc[on] == pytest.approx(want, rel=1e-12)
        assert sc[off] == SIGMA_C_INACTIVE
        assert c[4] == 0.0 and c[5] == 0.0
        # band rows: c = 0 in year, BOUND_C_INACTIVE off year; σ_c stays 0
        band_on = [6, 7] if t == "2020" else [8, 9]
        band_off = [8, 9] if t == "2020" else [6, 7]
        assert list(c[band_on]) == [0.0, 0.0]
        assert list(c[band_off]) == [BOUND_C_INACTIVE] * 2
        assert list(sc[6:]) == [0.0] * 4


def test_hard_equality_rows_stay_active_in_every_year(tmp_path):
    acc = _make_toy_acc()
    eng = ConstraintEngine(
        acc, storage_dir=str(tmp_path / "const"), sigma_a_cv_min=0.0,
        sigma_a_abs_floor=0.0, sigma_c_cv_min=0.0, sigma_c_abs_floor=0.0,
        nodata_anchor_cv=0.0)
    eng.register(MassBalanceBuilder())
    cr = eng.run(_make_toy_agg_result(acc), YEARS, persist=False)
    for t in YEARS:
        assert (cr.timestep_data[t]["c"] == 0.0).all()
        assert (cr.timestep_data[t]["sigma_c"] == 0.0).all()
