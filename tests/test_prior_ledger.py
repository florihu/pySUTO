"""
test_prior_ledger.py
====================
The bounds rule of ``PriorLedger``: every write is clipped to the edge bounds, the clip
widens σ to the clip gap (and warns), and a proposed value is validated before it is
clipped.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pysuto.impute import ImputationEngine, PriorLedger, run_imputer
from pysuto.impute import engine as engine_module
from pysuto.impute.base import BaseImputer
from pysuto.lp import lp_combine


def _bounds(n=10, lo=0.0, hi=3.0):
    return SimpleNamespace(l=np.full(n, lo), u=np.full(n, hi))


def _ledger(bounds=None, label=None, p=1.3):
    ledger = PriorLedger(np.full(10, np.nan), np.full(10, np.nan),
                         bounds or _bounds(), strict_scope=True, edge_label=label, p=p)
    ledger.open("w", None, np.ones(10, dtype=bool))
    return ledger


class TestWriteClips:

    def test_a_value_above_the_upper_bound_is_clipped_warned_and_widens_sigma(self):
        ledger = _ledger(label=lambda e: f"edge-{e}")
        with pytest.warns(UserWarning, match=r"edge-2.*clipped to 3"):
            assert ledger.write(2, 5.0, 0.5, 0, "m", [], [])
        (row,) = ledger.close()
        wide = lp_combine([0.5, 2.0], 1.3)
        assert ledger.f[2] == 3.0 and ledger.sigma[2] == wide
        assert row["f_after"] == 3.0 and row["sigma_after"] == wide

    def test_a_value_below_the_lower_bound_is_clipped(self):
        ledger = _ledger()
        with pytest.warns(UserWarning, match="clipped"):
            ledger.write(1, -4.0, 0.5, 0, "m", [], [])
        assert ledger.f[1] == 0.0

    def test_a_value_inside_the_bounds_warns_nothing(self, recwarn):
        _ledger().write(1, 2.0, 0.5, 0, "m", [], [])
        assert not recwarn.list

    def test_the_validation_sees_the_proposed_value_not_the_clipped_one(self):
        ledger = _ledger()
        with pytest.raises(ValueError, match="non-finite"):
            ledger.write(1, np.inf, 0.5, 0, "m", [], [])
        assert np.isnan(ledger.f[1])

    def test_write_many_clips_each_value_and_warns_once_per_clip(self):
        ledger = _ledger()
        with pytest.warns(UserWarning) as rec:
            ledger.write_many(np.array([1, 2, 3]), np.array([5.0, 1.0, -1.0]),
                              np.array([0.1, 0.2, 0.3]), 0, "m")
        assert len(rec) == 2
        assert ledger.f[[1, 2, 3]].tolist() == [3.0, 1.0, 0.0]
        want = [lp_combine([0.1, 2.0], 1.3), 0.2, lp_combine([0.3, 1.0], 1.3)]
        np.testing.assert_allclose(ledger.sigma[[1, 2, 3]], want, rtol=1e-12)
        np.testing.assert_allclose([r["sigma_after"] for r in ledger.close()], want,
                                   rtol=1e-12)

    def test_write_many_log_records_the_clipped_value(self):
        ledger = _ledger()
        with pytest.warns(UserWarning):
            ledger.write_many(np.array([1, 2]), np.array([5.0, 1.0]),
                              np.array([0.1, 0.2]), 0, "m")
        assert [r["f_after"] for r in ledger.close()] == [3.0, 1.0]

    def test_the_exponent_of_the_ledger_sets_the_widening(self):
        ledger = _ledger(p=2.0)
        with pytest.warns(UserWarning):
            ledger.write(2, 5.0, 0.5, 0, "m", [], [])
        np.testing.assert_allclose(ledger.sigma[2], np.hypot(0.5, 2.0), rtol=1e-12)

    def test_a_value_bounded_first_is_not_widened_again_by_the_write(self):
        ledger = _ledger()
        val, sig, _ = ledger.bound(2, 5.0, 0.5, widen_p=1.3)
        assert ledger.write(2, val, sig, 0, "m", [], [])
        assert ledger.sigma[2] == sig

    def test_the_engine_hands_its_exponent_to_the_ledger(self, monkeypatch):
        seen = []

        class _Spy(PriorLedger):
            def __init__(self, *args, **kwargs):
                seen.append(kwargs["p"])
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(engine_module, "PriorLedger", _Spy)
        agg = SimpleNamespace(f_agg=np.ones(10), sigma_agg=np.ones(10))
        ImputationEngine(SimpleNamespace(bounds=_bounds()), p=2.0).run(agg)
        assert seen == [2.0]


class TestBound:

    def test_widen_adds_the_clip_gap_to_sigma_by_lp_combine(self):
        val, sig, clipped = _ledger().bound(2, 5.0, 0.5, widen_p=1.3)
        assert (val, clipped) == (3.0, True)
        assert sig == lp_combine([0.5, 2.0], 1.3)

    def test_keep_leaves_sigma_alone(self):
        assert _ledger().bound(2, 5.0, 0.5) == (3.0, 0.5, True)

    def test_a_value_inside_the_bounds_is_returned_unchanged(self):
        assert _ledger().bound(2, 1.0, 0.5, widen_p=1.3) == (1.0, 0.5, False)


class _Overshoot(BaseImputer):
    """Writes 5.0 on edge 1 and 0.5 times the observed edge 0 on edge 2."""

    id = "overshoot"

    def writer_scope(self, acc):
        return np.ones(acc.n_edges, dtype=bool)

    def impute(self, ledger, step, acc_struct):
        ledger.write(1, 5.0, 0.5, step, "m", [], [])
        ledger.write(2, 0.5 * float(ledger.f[0]), 0.2, step, "m", [], [])


class _Halver(_Overshoot):
    """A later imputer: edge 3 = half of edge 1, which the earlier imputer wrote."""

    id = "halver"

    def impute(self, ledger, step, acc_struct):
        ledger.write(3, 0.5 * float(ledger.f[1]), 0.1, step, "m", [], [])


class TestEquivalentToThePostStepClip:

    def test_values_equal_a_post_hoc_clip_and_sigma_is_widened(self):
        """The old engine pass clipped after each step and kept σ. A write inside a step
        reads the same f both ways while no write reads a clipped value of its own step;
        a later imputer (edge 3) reads the clipped value both ways."""
        def run(hi, post_clip):
            acc = SimpleNamespace(n_edges=10, bounds=_bounds(hi=hi))
            f, s = np.full(10, np.nan), np.full(10, np.nan)
            f[0], s[0] = 1.0, 0.1
            for imp in (_Overshoot(), _Halver()):
                run_imputer(imp, f, s, 0, acc)
                if post_clip:
                    f[:] = np.clip(f, 0.0, 3.0)
            return f, s

        f_old, s_old = run(1e9, post_clip=True)
        with pytest.warns(UserWarning, match="clipped"):
            f_new, s_new = run(3.0, post_clip=False)
        np.testing.assert_array_equal(f_new, f_old)
        s_old[1] = lp_combine([0.5, 2.0], 1.3)      # the one clip widens σ to its gap
        np.testing.assert_allclose(s_new, s_old, rtol=1e-12)
        assert f_new[1] == 3.0 and f_new[3] == 1.5
