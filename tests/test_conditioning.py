"""test_conditioning.py
=====================
The σ conditioning rules of :mod:`pysuto._conditioning` (U4-S1-1, #284): the σ_a
floor and ceiling, the σ_c floor and hard mask, and the refusal of a NaN.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

from pysuto._conditioning import (
    DEFAULT_CONDITIONING, Conditioning, condition_prior, condition_sigma_c,
)


class TestConditionPrior:

    def test_the_floor_is_the_larger_of_the_absolute_and_the_relative_one(self):
        a_0 = np.array([0.0, 1e6, 10.0])
        sig = np.array([1e-12, 1e-12, 4.0])
        a, s = condition_prior(a_0, sig, floor_abs=1e-8, floor_rel=1e-5)
        np.testing.assert_array_equal(a, a_0)
        # |a_0| = 0 -> abs floor; |a_0| = 1e6 -> 1e-5 * 1e6 = 10; a σ above its floor stays
        assert np.allclose(s, [1e-8, 10.0, 4.0], rtol=1e-12)

    def test_the_ceiling_is_the_factor_times_the_largest_finite_positive_sigma(self):
        sig = np.array([2.0, 5.0, 1e40, 0.0])        # 1e40 and 0 do not set the ceiling
        _, s = condition_prior(np.zeros(4), sig, ceiling_factor=10.0)
        assert s[0] == 2.0 and s[1] == 5.0
        assert s[2] == pytest.approx(50.0, rel=1e-12)    # capped at 10 * 5
        assert s[3] == pytest.approx(1e-8, rel=1e-12)    # lifted to the floor

    def test_inputs_are_not_mutated(self):
        a_0, sig = np.array([1.0, 2.0]), np.array([1e-12, 3.0])
        condition_prior(a_0, sig)
        np.testing.assert_array_equal(a_0, [1.0, 2.0])
        np.testing.assert_array_equal(sig, [1e-12, 3.0])

    @pytest.mark.parametrize("which", ["a_0", "sigma_a"])
    def test_a_nan_raises_and_names_its_position(self, which):
        a_0, sig = np.ones(4), np.ones(4)
        {"a_0": a_0, "sigma_a": sig}[which][2] = np.nan
        with pytest.raises(ValueError, match=rf"NaN entries in {which}.*\[2\]"):
            condition_prior(a_0, sig)


class TestConditionSigmaC:

    def test_values_below_the_floor_are_lifted_to_it(self):
        s = condition_sigma_c(np.array([0.0, 1e-12, 0.5]), floor=1e-9)
        assert np.allclose(s, [1e-9, 1e-9, 0.5], rtol=1e-12)

    def test_the_hard_mask_zeroes_hard_rows_after_flooring(self):
        s = condition_sigma_c(np.array([0.0, 0.5]), hard_mask=np.array([True, False]))
        np.testing.assert_array_equal(s, [0.0, 0.5])

    def test_a_nan_raises_also_under_a_hard_mask(self):
        with pytest.raises(ValueError, match="NaN entries in sigma_c"):
            condition_sigma_c(np.array([np.nan, 0.5]), hard_mask=np.array([True, False]))


class TestConditioning:
    """:class:`Conditioning`, the four floors as one value."""

    def test_defaults_are_the_library_floors(self):
        assert Conditioning().as_stage_config() == DEFAULT_CONDITIONING

    def test_the_methods_apply_its_own_floors(self):
        cond = Conditioning(sigma_a_floor_abs=0.5, sigma_a_ceiling_factor=0.5,
                            sigma_c_floor=4.0)
        a, s = cond.prior(np.array([0.0, 0.0, 0.0]), np.array([0.1, 1.0, 9.0]))
        np.testing.assert_array_equal(s, [0.5, 1.0, 4.5])
        np.testing.assert_array_equal(
            cond.sigma_c(np.array([0.0, 1.0, 9.0]),
                         hard_mask=np.array([True, False, False])),
            [0.0, 4.0, 9.0])

    def test_prior_of_conditions_the_cold_prior_and_sigma_a_of_a_run(self):
        class _Run:
            a_prior_global = np.array([0.0, 1e6])
            sigma_a        = np.array([1e-12, 1e-12])
            a0             = np.array([7.0, 7.0])       # never the source
        cond = Conditioning()
        a, s = cond.prior_of(_Run())
        a_ref, s_ref = cond.prior(_Run.a_prior_global, _Run.sigma_a)
        np.testing.assert_array_equal(a, a_ref)
        np.testing.assert_array_equal(s, s_ref)

    def test_from_stage_config_reads_the_record_and_fills_the_defaults(self, caplog):
        rec = {**DEFAULT_CONDITIONING, "sigma_c_floor": 5e-9, "prior_mode": "cold"}
        assert Conditioning.from_stage_config(rec).sigma_c_floor == 5e-9
        with caplog.at_level(logging.WARNING, logger="pysuto.conditioning"):
            cond = Conditioning.from_stage_config({"sigma_c_floor": 5e-9}, "opt_x")
        assert cond.sigma_a_floor_abs == DEFAULT_CONDITIONING["sigma_a_floor_abs"]
        assert "opt_x" in caplog.text

    def test_soft_sigma_c_gives_hard_rows_one_and_refuses_a_soft_row_at_the_floor(self):
        cond = Conditioning()
        out = cond.soft_sigma_c(np.array([0.0, 2.0]), np.array([False, True]), "2020")
        np.testing.assert_array_equal(out, [1.0, 2.0])
        with pytest.raises(ValueError, match="2020"):
            cond.soft_sigma_c(np.array([0.0, 2.0]), np.array([True, True]), "2020")

    def test_soft_sigma_c_is_the_floored_soft_rows_and_one_on_hard_rows_bit_for_bit(self):
        cond = Conditioning(sigma_c_floor=0.5)
        sc = np.array([0.0, 0.75, 3.0, 0.0, 12.5])
        soft = np.array([False, True, True, False, True])
        want = np.ones(sc.size)
        want[soft] = np.maximum(sc[soft], 0.5)
        np.testing.assert_array_equal(cond.soft_sigma_c(sc, soft, "2020"), want)
