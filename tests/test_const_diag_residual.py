"""
test_const_diag_residual.py
===========================
Tests that the Stage-3 diagnostics share one prior residual ``G·a0 − c`` and one
loader: :class:`pysuto.diag.ConstDiagnostic` plots its absolute value and loads a saved
run through :class:`pysuto.registry.ConstraintRunRegistry`. The toy run is that of
``test_solver.py``.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from test_solver import _make_toy_run  # type: ignore

from pysuto.diag import ConstDiagnostic, ConstStatsDiagnostic
from pysuto.diag.stats._core import timestep_for_year
from pysuto.registry import ConstraintRunRegistry


@pytest.fixture
def toy_run():
    run = _make_toy_run()
    # the columns the figures and the table read beyond the solver fixture's
    run.row_meta = run.row_meta.assign(
        type      = ["massbal", "sum", "ratio"] * 2,
        variant   = ["massbal", "anchor", "ratioeq"] * 2,
        valuation = "Mass",
    )
    return run


def test_the_figure_residual_is_the_table_residual_row_for_row(toy_run):
    cd = ConstDiagnostic(toy_run)
    for year in toy_run.timestep_data:
        table = ConstStatsDiagnostic(toy_run, years=(year,)).constraint_table(year)
        resid, _c, t = cd._prior_residual_at(year)
        assert t == year
        rows = (toy_run.row_meta["time"].astype(str).values == year)
        ids  = toy_run.row_meta["constraint_id"].to_numpy()[rows]
        by_id = table.set_index("constraint_id")["residual"]
        np.testing.assert_array_equal(resid[rows], by_id.loc[ids].to_numpy())


def test_from_saved_matches_the_diagnostic_of_the_loaded_run(toy_run, tmp_path):
    toy_run.agg_id = "imp_toy"
    ConstraintRunRegistry(str(tmp_path)).register(toy_run)
    run_dir = str(tmp_path / toy_run.run_id)

    saved = ConstDiagnostic.from_saved(run_dir, label="toy")

    reg = ConstraintRunRegistry(str(tmp_path))
    reg.load_index()
    live = ConstDiagnostic(reg.load(toy_run.run_id), label="toy")

    assert saved.summary() == live.summary()
    saved_paths = saved.plot()
    live_paths  = live.plot(str(tmp_path / "live"))
    assert [os.path.dirname(p) for p in saved_paths] == [os.path.join(run_dir, "diag")] * 4
    assert [os.path.basename(p) for p in saved_paths] == \
           [os.path.basename(p) for p in live_paths]


def test_the_prior_residual_is_g_a0_minus_c(toy_run):
    cd = ConstDiagnostic(toy_run)
    for year, td in toy_run.timestep_data.items():
        resid, c, t = cd._prior_residual_at(year)
        assert t == year
        np.testing.assert_array_equal(resid, toy_run.G.dot(toy_run.a0) - td["c"])


def test_an_unknown_year_raises_key_error(toy_run):
    with pytest.raises(KeyError, match="1900"):
        timestep_for_year(toy_run.timestep_data, "1900")
