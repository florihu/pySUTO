"""
test_relation_emit.py
=====================
A :class:`~pysuto.relation.relation.Relation` is one object; ``emit`` turns it into rows of
a ``ConstraintBlock`` (G row, c, σ_c, ``constraint_id``, ``row_meta``).
"""

from __future__ import annotations

import numpy as np
import pytest

from pysuto.constraints.activation import (
    BOUND_C_INACTIVE, SIGMA_C_INACTIVE, RatioSigma, rows_at,
)
from pysuto.constraints.base import concat_blocks
from pysuto.constraints.emit import emit
from pysuto.constraints.naming import ROW_META_COLS
from pysuto.relation.relation import Relation


def _balance(hard: bool = True, sigma: float = 0.0) -> Relation:
    return Relation(
        edges        = np.array([3, 1, 7], dtype=np.int64),
        coefficients = np.array([1.0, 1.0, -1.0]),
        type         = "massbal",
        variant      = "massbal",
        specs        = ("Ore", "A", "Mass"),
        time         = "2020",
        valuation    = "Mass",
        rhs          = 0.0,
        sense        = "eq",
        hard         = hard,
        sigma        = sigma,
        meta         = {"sector": "Ore", "region": "A", "entity": "Flow"},
    )


def _ratio(r: float, sigma_r: float, time: str = "2020") -> Relation:
    return Relation(
        edges        = np.array([5, 2], dtype=np.int64),
        coefficients = np.array([1.0, -r]),
        type         = "ratio",
        variant      = "conc",
        specs        = ("a.A-b.A", "c.A-d.A", "Mass", "Mass"),
        time         = time,
        valuation    = "Mass",
        hard         = False,
        sigma        = sigma_r,
        n_num        = 1,
    )


class TestEmit:

    def test_relation_emits_row_c_sigma_and_id(self):
        block = emit([_balance()], n_edges=10)
        assert block.G_rows.shape == (1, 10)
        row = block.G_rows.toarray()[0]
        np.testing.assert_array_equal(row[[1, 3, 7]], [1.0, 1.0, -1.0])
        assert block.G_rows.nnz == 3
        assert block.c.tolist() == [0.0]
        assert block.sigma_c.tolist() == [0.0]
        rm = block.row_meta
        assert list(rm.columns) == ROW_META_COLS
        assert rm.loc[0, "constraint_id"] == "massbal_massbal_Ore_A_Mass_2020"
        assert rm.loc[0, "type"] == "massbal"
        assert bool(rm.loc[0, "is_hard"]) and rm.loc[0, "sense"] == "eq"
        assert rm.loc[0, "time"] == "2020" and rm.loc[0, "valuation"] == "Mass"
        assert rm.loc[0, "entity"] == "Flow" and rm.loc[0, "entity_sub"] is None

    def test_soft_row_carries_sigma_and_rhs(self):
        rel = _balance(hard=False, sigma=2.5)
        rel.rhs = 4.0
        block = emit([rel], n_edges=10)
        assert block.c.tolist() == [4.0] and block.sigma_c.tolist() == [2.5]
        assert not bool(block.row_meta.loc[0, "is_hard"])

    def test_hard_row_has_zero_sigma_whatever_sigma_says(self):
        block = emit([_balance(hard=True, sigma=9.0)], n_edges=10)
        assert block.sigma_c.tolist() == [0.0]

    def test_le_sense_is_carried_to_row_meta(self):
        rel = _balance()
        rel.sense = "le"
        assert emit([rel], n_edges=10).row_meta.loc[0, "sense"] == "le"

    def test_empty_is_an_empty_block(self):
        block = emit([], n_edges=10)
        assert block.G_rows.shape == (0, 10)
        assert list(block.row_meta.columns) == ROW_META_COLS

    def test_row_order_follows_relation_order(self):
        block = emit([_ratio(0.5, 0.1, "2021"), _ratio(0.5, 0.1, "2020")], n_edges=10)
        assert block.row_meta["time"].tolist() == ["2021", "2020"]

    def test_unknown_sense_raises(self):
        rel = _balance()
        rel.sense = "ge"
        with pytest.raises(ValueError):
            emit([rel], n_edges=10)


def _band(time: str = "2020", bound: float = 2.0) -> Relation:
    rel = _balance()
    rel.sense, rel.time, rel.rhs = "le", time, 0.0
    rel.coefficients = np.array([1.0, -bound, 1.0])
    return rel


class TestRatioSigma:

    def test_symmetric_scale_and_year_deactivation(self):
        rels = [_ratio(0.5, 0.1), _ratio(0.5, 0.1, "2021")]
        block = emit(rels, n_edges=10, gated=True,
                     rules=(RatioSigma.from_relations(rels, 0.02, 1.0),))
        f = np.zeros(10)
        f[5], f[2] = 3.0, 10.0            # numerator 3, r·denominator 5 -> scale 5
        _, sig = rows_at(block, "2020", f, f)
        assert sig[0] == pytest.approx(0.1 * 5.0, rel=1e-12)
        assert sig[1] == SIGMA_C_INACTIVE

    def test_floors_and_denominator_mode(self):
        flat = _ratio(0.0, 0.1)
        flat.scale_mode = "denominator"
        rels = [_ratio(0.5, 0.0), flat]
        rule = RatioSigma.from_relations(rels, sigma_rel_floor=0.02, scale_abs_floor=1.0)
        block = emit(rels, n_edges=10, rules=(rule,))
        f = np.zeros(10)
        f[2] = 40.0                       # the denominator edge of both rows
        _, sig = rows_at(block, "2020", f, f)
        assert sig[0] == pytest.approx(0.02 * max(0.5 * 40.0, 1.0), rel=1e-12)
        assert sig[1] == pytest.approx(0.1 * 40.0, rel=1e-12)   # throughput alone


class TestGating:

    def test_a_soft_row_of_another_year_is_switched_off(self):
        soft = _balance(hard=False, sigma=2.0)
        soft.rhs = 4.0
        other = _balance(hard=False, sigma=2.0)
        other.rhs, other.time = 4.0, "2021"
        block = emit([soft, other], n_edges=10, gated=True)
        c, sig = rows_at(block, "2020", np.zeros(10), np.zeros(10))
        assert c.tolist() == [4.0, 0.0]
        assert sig.tolist() == [2.0, SIGMA_C_INACTIVE]
        c, sig = rows_at(block, "2021", np.zeros(10), np.zeros(10))
        assert c.tolist() == [0.0, 4.0]
        assert sig.tolist() == [SIGMA_C_INACTIVE, 2.0]

    def test_a_hard_le_row_of_another_year_gets_the_inactive_rhs(self):
        block = emit([_band("2020"), _band("2021")], n_edges=10, gated=True)
        c, sig = rows_at(block, "2020", np.zeros(10), np.zeros(10))
        assert c.tolist() == [0.0, BOUND_C_INACTIVE]
        assert sig.tolist() == [0.0, 0.0]

    def test_a_row_without_a_time_stays_active(self):
        rel = _balance(hard=False, sigma=2.0)
        rel.time = None
        block = emit([rel], n_edges=10, gated=True, keep_untimed=True)
        c, sig = rows_at(block, "2020",
                         np.zeros(10), np.zeros(10))
        assert c.tolist() == [0.0] and sig.tolist() == [2.0]

    def test_an_ungated_block_is_the_same_in_every_year(self):
        block = emit([_balance(), _balance()], n_edges=10)
        assert block.gated is None
        for t in ("2020", "2021"):
            c, sig = rows_at(block, t, np.zeros(10), np.zeros(10))
            assert c.tolist() == [0.0, 0.0] and sig.tolist() == [0.0, 0.0]

    def test_a_hard_equality_cannot_be_gated(self):
        with pytest.raises(ValueError, match="cannot be switched off"):
            emit([_balance()], n_edges=10, gated=True)

    def test_a_soft_inequality_cannot_be_gated(self):
        rel = _balance(hard=False, sigma=1.0)
        rel.sense = "le"
        with pytest.raises(ValueError, match="cannot be switched off"):
            emit([rel], n_edges=10, gated=True)


class TestConcat:

    def test_gates_and_rules_follow_their_rows(self):
        ratios = [_ratio(0.5, 0.1, "2020"), _ratio(0.5, 0.1, "2021")]
        a = emit([_balance(), _balance()], n_edges=10)                  # ungated
        b = emit(ratios, n_edges=10, gated=True,
                 rules=(RatioSigma.from_relations(ratios, 0.02, 1.0),))
        block = concat_blocks([a, emit([], n_edges=10), b], n_edges=10)
        assert block.gated.tolist() == [False, False, True, True]
        assert block.rules[0].rows.tolist() == [2, 3]
        f = np.zeros(10)
        f[5], f[2] = 3.0, 10.0
        c, sig = rows_at(block, "2020", f, f)
        assert sig[:2].tolist() == [0.0, 0.0]
        assert sig[2] == pytest.approx(0.1 * 5.0, rel=1e-12)
        assert sig[3] == SIGMA_C_INACTIVE

    def test_no_rows_is_an_empty_block(self):
        assert concat_blocks([emit([], n_edges=10)], n_edges=10).G_rows.shape == (0, 10)
