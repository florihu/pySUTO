"""
test_optrun.py
==============
Tests for :mod:`pysuto.optrun`: the year-local periods of an opt run assembled into one
solution, and the loader that resolves an opt run, its const parent and its recorded
conditioning. The toy fixtures are those of ``test_solver.py``.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from test_solver import _make_toy_run, make_solver  # type: ignore

from pysuto._conditioning import Conditioning
from pysuto.optrun import OptRun, OptSolution, load_opt_run
from pysuto.registry import ConstraintRunRegistry


@pytest.fixture
def toy(monkeypatch):
    """The solved toy run: ``(year-local results, ConstraintRun, solver)``."""
    run = _make_toy_run()
    s = make_solver(const_dir="unused", verbose_first_solve=False, prior_mode="cold")
    monkeypatch.setattr(s, "load_run", lambda _rid: run)
    return s.solve_all("toy_run"), run, s


class TestOptSolution:

    def test_each_period_lands_on_its_own_columns_and_rows(self, toy):
        results, run, _ = toy
        sol = OptSolution.from_periods(results, run)
        assert sol.F.shape == (run.G.shape[1],)
        assert sol.residuals.shape == (run.G.shape[0],)
        for r in results.values():
            np.testing.assert_array_equal(sol.F[r.cols_t], r.F_opt)
            np.testing.assert_array_equal(sol.residuals[r.rows_t], r.residuals)
            np.testing.assert_array_equal(sol.c_star[r.rows_t], r.c_star)
        assert sol.periods == results

    def test_the_periods_partition_the_run(self, toy):
        results, run, _ = toy
        cols = np.concatenate([r.cols_t for r in results.values()])
        rows = np.concatenate([r.rows_t for r in results.values()])
        np.testing.assert_array_equal(np.sort(cols), np.arange(run.G.shape[1]))
        np.testing.assert_array_equal(np.sort(rows), np.arange(run.G.shape[0]))

    def test_a_full_vector_period_raises(self, toy):
        results, run, _ = toy
        first = next(iter(results))
        legacy = {**results, first: dataclasses.replace(results[first],
                                                         cols_t=None, rows_t=None)}
        with pytest.raises(ValueError, match="no cols_t / rows_t"):
            OptSolution.from_periods(legacy, run)


class TestFromResults:

    def test_no_conditioning_takes_the_library_defaults(self, toy):
        results, run, _ = toy
        assert OptRun.from_results(results, run).conditioning == Conditioning()

    def test_a_given_conditioning_is_kept(self, toy):
        results, run, _ = toy
        cond = Conditioning(sigma_c_floor=0.123)
        assert OptRun.from_results(results, run, cond).conditioning == cond


class TestLoadOptRun:

    def _persist(self, toy, tmp_path):
        results, run, s = toy
        run.agg_id = "imp_toy"
        (tmp_path / "const").mkdir()
        ConstraintRunRegistry(str(tmp_path / "const")).register(run)
        opt_id = s.persist(run_id=run.run_id, results=results,
                           output_dir=str(tmp_path / "opt"), const_run_id=run.run_id)
        return opt_id, str(tmp_path / "opt"), str(tmp_path / "const")

    def test_the_loaded_run_equals_the_live_one(self, toy, tmp_path):
        results, run, s = toy
        opt_id, opt_dir, const_dir = self._persist(toy, tmp_path)
        loaded = load_opt_run(opt_id, opt_dir=opt_dir, const_dir=const_dir)
        live = OptRun.from_results(results, run, s.conditioning)
        assert loaded.opt_run_id == opt_id
        assert loaded.const_run.run_id == run.run_id
        assert loaded.conditioning == s.conditioning
        assert loaded.sidecar["parents"]["upstream"]["const_run_id"] == run.run_id
        assert list(loaded.solution.periods) == list(live.solution.periods)
        for name in ("F", "c_star", "residuals"):
            np.testing.assert_array_equal(getattr(loaded.solution, name),
                                          getattr(live.solution, name))

    def test_an_unknown_opt_run_names_the_known_ones(self, toy, tmp_path):
        opt_id, opt_dir, const_dir = self._persist(toy, tmp_path)
        with pytest.raises(KeyError, match="not in") as err:
            load_opt_run("opt_nope", opt_dir=opt_dir, const_dir=const_dir)
        assert opt_id in str(err.value)
