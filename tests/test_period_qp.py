"""
test_period_qp.py
=================
Tests of :class:`pysuto.period.PeriodQP`: a period's rows and σ selected once, and the
QP, the feasibility probe, the objective score and the read-back served from them.
The toy runs are those of ``test_solver.py``.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from pysuto._conditioning import Conditioning
from pysuto.period import PeriodQP, free_rows
from pysuto.qp import QPProblem

from test_solver import _block_run, _make_infeasible_run, _make_toy_run, _make_wide_sigma_run


# ---------------------------------------------------------------------------
# Row realisation (#11): (sense, is_hard) → layout
# ---------------------------------------------------------------------------

class TestRowLayout:
    """One test per cell of the {sense} × {is_hard} table."""

    def test_soft_eq_is_a_slack_row_first(self):
        from pysuto.period import row_layout
        lay = row_layout(["eq"], [False])
        assert (lay.n_slack, lay.n_eq, lay.n_le) == (1, 0, 0)

    def test_hard_eq_is_an_equality_row(self):
        from pysuto.period import row_layout
        lay = row_layout(["eq"], [True])
        assert (lay.n_slack, lay.n_eq, lay.n_le) == (0, 1, 0)

    def test_hard_le_is_an_inequality_row(self):
        from pysuto.period import row_layout
        lay = row_layout(["le"], [True])
        assert (lay.n_slack, lay.n_eq, lay.n_le) == (0, 0, 1)

    def test_soft_le_is_not_implemented(self):
        from pysuto.period import row_layout
        with pytest.raises(NotImplementedError, match="soft inequality"):
            row_layout(["eq", "le"], [True, False])

    def test_unknown_sense_raises(self):
        from pysuto.period import row_layout
        with pytest.raises(ValueError, match="unknown row sense"):
            row_layout(["eq", "ge"], [True, True])

    def test_perm_orders_soft_then_hard_eq_then_le_keeping_original_order(self):
        from pysuto.period import row_layout
        sense   = ["le", "eq", "eq", "le", "eq", "eq"]
        is_hard = [True, True, False, True, False, True]
        lay = row_layout(sense, is_hard)
        np.testing.assert_array_equal(lay.perm, [2, 4, 1, 5, 0, 3])
        assert (lay.n_slack, lay.n_eq, lay.n_le) == (2, 2, 2)


class TestFreeRows:

    def test_a_free_row_is_a_soft_equality(self):
        got = free_rows(["eq", "eq", "le", "le"], [False, True, True, True])
        np.testing.assert_array_equal(got, [True, False, False, False])


# ---------------------------------------------------------------------------
# PeriodQP
# ---------------------------------------------------------------------------

def _period(run, t="2020", **kw):
    return PeriodQP(run, t, Conditioning(), **kw)


class TestSelection:
    """The period's rows and edges are selected once, and σ is the conditioned one."""

    def test_the_second_period_of_the_toy_selects_its_own_rows_and_edges(self):
        run = _make_toy_run()
        p = _period(run, "2021")
        np.testing.assert_array_equal(p.rows, [3, 4, 5])
        np.testing.assert_array_equal(p.cols, [3, 4, 5])
        np.testing.assert_array_equal(p.c, [0.0, 1.5, 0.0])
        np.testing.assert_array_equal(p.a_seed, [1.0, 2.0, 3.0])

    def test_sigma_a_is_conditioned_with_the_given_floors(self):
        run = _make_wide_sigma_run()
        cond = Conditioning(sigma_a_floor_abs=0.5)
        p = PeriodQP(run, "2020", cond)
        np.testing.assert_array_equal(
            p.sigma_a, cond.prior(run.a_prior_global, run.sigma_a)[1][p.cols])
        assert p.sigma_a.min() >= 0.5 > run.sigma_a.min()

    def test_a_prior_conditioned_once_by_the_caller_gives_the_same_period(self):
        run = _make_wide_sigma_run()
        prior = Conditioning().prior(run.a_prior_global, run.sigma_a)
        alone, shared = _period(run), _period(run, prior=prior)
        np.testing.assert_array_equal(alone.sigma_a, shared.sigma_a)
        np.testing.assert_array_equal(alone.a_seed, shared.a_seed)

    def test_an_unknown_qp_variables_raises(self):
        with pytest.raises(ValueError, match="qp_variables"):
            _period(_make_toy_run(), qp_variables="duals")

    def test_an_unknown_period_raises(self):
        with pytest.raises(KeyError):
            _period(_make_toy_run(), "1999")


class TestFormulate:
    """Toy period: rows zero (hard =), free (soft, σ_c 0.5), nonneg (hard ≤); σ_a = 1."""

    def test_flows_is_the_sigma_weighted_qp_over_a_and_eps(self):
        p = _period(_make_toy_run())
        qp = p.formulate().qp
        # QP row order: soft, hard =, ≤ ; x = [a0 a1 a2 ε]
        np.testing.assert_array_equal(qp.P.toarray(), np.diag([2.0, 2.0, 2.0, 8.0]))
        np.testing.assert_array_equal(qp.q, [-2.0, -4.0, -6.0, 0.0])
        np.testing.assert_array_equal(qp.A_eq.toarray(), [[1, 0, 0, -1], [1, 1, -1, 0]])
        np.testing.assert_array_equal(qp.b_eq, [1.0, 0.0])
        np.testing.assert_array_equal(qp.A_le.toarray(), [[1, -2, 0, 0]])
        np.testing.assert_array_equal(qp.b_le, [0.0])
        assert (qp.n_a, qp.n_eps) == (3, 1)

    def test_defects_is_the_same_qp_for_d_with_q_zero_and_b_shifted(self):
        p = _period(_make_toy_run(), qp_variables="defects")
        pp = p.formulate()
        np.testing.assert_array_equal(pp.qp.q, np.zeros(4))
        np.testing.assert_array_equal(pp.qp.b_eq, [1.0 - 1.0, 0.0 - 0.0])
        np.testing.assert_array_equal(pp.qp.b_le, [0.0 - (1.0 - 4.0)])
        np.testing.assert_array_equal(pp.a_shift, pp.a_prior)

    def test_a_given_prior_replaces_the_cold_seed(self):
        p = _period(_make_toy_run())
        prior = np.array([2.0, 2.0, 2.0])
        pp = p.formulate(prior)
        np.testing.assert_array_equal(pp.a_prior, prior)
        np.testing.assert_array_equal(pp.qp.q, [-4.0, -4.0, -4.0, 0.0])
        np.testing.assert_array_equal(p.a_seed, [1.0, 2.0, 3.0])

    def test_the_default_prior_is_a_copy_of_the_seed(self):
        p = _period(_make_toy_run())
        pp = p.formulate()
        pp.a_prior[0] = 99.0
        assert p.a_seed[0] == 1.0

    @pytest.mark.parametrize("bad", [0.0, 1e-9, np.nan])
    def test_a_soft_row_without_a_usable_sigma_c_raises_on_formulate_only(self, bad):
        run = _make_toy_run()
        run.timestep_data["2020"]["sigma_c"][1] = bad
        p = _period(run)
        p.probe()                                  # the probe has no σ_c
        with pytest.raises(ValueError, match="sigma_c"):
            p.formulate()

    def test_a_soft_inequality_has_no_qp(self):
        run = _make_toy_run()
        run.row_meta.loc[2, "is_hard"] = False
        with pytest.raises(NotImplementedError, match="soft inequality"):
            _period(run).formulate()


class TestReadBack:

    @pytest.mark.parametrize("qp_variables", ["flows", "defects"])
    def test_x_comes_back_as_flows_with_eps_and_c_star_in_row_order(self, qp_variables):
        p = _period(_make_toy_run(), qp_variables=qp_variables)
        pp = p.formulate()
        shift = pp.a_shift
        x = np.array([0.5, 1.0, 1.5, 0.25])       # [a - shift; ε]
        sol = pp.read_back(x, objective=10.0)
        np.testing.assert_array_equal(sol.F, shift + x[:3])
        np.testing.assert_array_equal(sol.eps, [0.25])
        np.testing.assert_array_equal(sol.c_star, [0.0, 1.25, 0.0])   # ε on the soft row
        np.testing.assert_array_equal(sol.residuals, p.G @ sol.F - p.c)
        assert sol.objective == 10.0 - pp.objective_offset

    def test_the_flows_offset_is_zero(self):
        assert _period(_make_toy_run()).formulate().objective_offset == 0.0

    def test_a_period_without_soft_rows_has_no_eps(self):
        run = _block_run(sp.csr_matrix(np.array([[1.0, -1.0]])), ["zero"],
                         {"2020": (np.zeros(1), np.zeros(1), np.ones(2), np.ones(2))})
        pp = _period(run).formulate()
        assert pp.qp.n_eps == 0
        sol = pp.read_back(np.array([1.0, 1.0]), 0.0)
        assert sol.eps.size == 0
        np.testing.assert_array_equal(sol.c_star, [0.0])


class TestProbe:

    def test_the_probe_is_the_hard_rows_plus_the_flow_bounds(self):
        run = _make_toy_run()
        qp = _period(run).probe()
        assert isinstance(qp, QPProblem) and qp.feasibility_only
        assert (qp.n_a, qp.n_eps) == (3, 0)
        np.testing.assert_array_equal(qp.q, np.zeros(3))
        np.testing.assert_array_equal(qp.A_eq.toarray(), [[1, 1, -1]])
        np.testing.assert_array_equal(qp.b_eq, [0.0])
        np.testing.assert_array_equal(
            qp.A_le.toarray(), [[1, -2, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                                [-1, 0, 0], [0, -1, 0], [0, 0, -1]])
        np.testing.assert_array_equal(qp.b_le, [0.0, 1e4, 1e4, 1e4, 0.0, 0.0, 0.0])

    def test_explain_infeasible_names_the_worst_hard_row(self):
        run = _make_infeasible_run()
        p = _period(run)
        msg = p.explain_infeasible(np.zeros(2))
        assert "r0_2020" in msg and "|residual|=1.000e+00" in msg

    def test_explain_infeasible_without_a_vector_says_so(self):
        assert "unavailable" in _period(_make_toy_run()).explain_infeasible(np.zeros(1))


class TestScore:

    def test_a_hand_worked_point(self):
        run = _make_wide_sigma_run()
        p = _period(run)
        F = p.a_seed.copy()
        out = p.score(F)
        assert out["edges"] == 0.0
        resid = p.G @ F - p.c
        assert out["sum_rows"] == pytest.approx(
            (resid[1] / 5.0) ** 2 + (resid[2] / 3.0) ** 2, rel=1e-12)
        assert out["total"] == out["edges"] + out["sum_rows"]

    def test_a_given_prior_is_scored_against(self):
        p = _period(_make_wide_sigma_run())
        F = p.a_seed + 1.0
        assert p.score(F)["edges"] == pytest.approx(((1.0 / p.sigma_a) ** 2).sum(), rel=1e-12)
        assert p.score(F, a_prior=F)["edges"] == 0.0

    def test_a_posterior_of_the_wrong_length_is_refused(self):
        with pytest.raises(ValueError, match="has 5 edges"):
            _period(_make_wide_sigma_run()).score(np.zeros(4))

    def test_the_hard_breach_is_the_largest_equality_or_le_violation(self):
        p = _period(_make_wide_sigma_run())
        F = p.a_seed.copy()
        F[3] = -20.0          # e3 < 0 breaks −e3 ≤ 0 by 20; balance moves too
        assert p.score(F)["max_hard_violation"] >= 20.0
