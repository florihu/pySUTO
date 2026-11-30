"""
test_stage3_split.py
====================
The jobs ``ConstraintEngine.run`` orchestrates, each through its own interface (#251):
the Lp lift of σ (``pysuto._sigma_lift``), the flat-prior flag and pin
(``constraints.anchors``, ``constraints.bounds``) and the split of the build-time checks
into a validator that raises and a report that only logs (``constraints.validate``).
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from test_constraints import _make_toy_acc, _make_toy_agg_result

from pysuto._sigma_lift import SigmaLift
from pysuto.constraints import ConstraintEngine, MassBalanceBuilder
from pysuto.constraints.anchors import pin_mask, require_flat_prior
from pysuto.constraints.bounds import pin_to_zero
from pysuto.constraints.validate import report, validate


class TestSigmaLift:

    def test_inactive_lift_returns_the_input(self):
        sigma = np.array([1.0, 2.0])
        lift = SigmaLift(0.0, 0.0, 1.3)
        assert not lift.active
        assert lift.lift_prior(sigma, np.ones(2)) is sigma

    def test_lift_rows_lifts_soft_rows_only(self):
        lift = SigmaLift(0.1, 0.0, 2.0)
        td = {"2020": {"c": np.array([10.0, 10.0]), "sigma_c": np.array([0.0, 0.5])}}
        lift.lift_rows(td, np.array([False, True]))
        np.testing.assert_array_equal(td["2020"]["sigma_c"][0], 0.0)    # hard row stays 0
        assert td["2020"]["sigma_c"][1] == pytest.approx(np.hypot(0.5, 1.0), rel=1e-12)


class TestFlatPriorFlag:

    def test_missing_flag_raises(self):
        agg = SimpleNamespace(flat_prior=None, f_agg=np.zeros(3))
        with pytest.raises(ValueError, match="carries no flat_prior"):
            require_flat_prior(agg)

    def test_pin_mask_spares_the_excluded_sectors_and_pin_to_zero_pins_it(self):
        acc = _make_toy_acc()
        flat = np.ones(acc.n_edges, dtype=bool)
        sector = acc.edge_meta["from_sector"].iloc[0]
        mask = pin_mask(flat, acc, (sector,))
        assert not mask[acc.edge_meta["from_sector"].to_numpy() == sector].any()
        l, u = np.ones(acc.n_edges), np.full(acc.n_edges, 5.0)
        l, u = pin_to_zero(l, u, mask)
        assert (l[mask] == 0.0).all() and (u[mask] == 0.0).all()
        assert (l[~mask] == 1.0).all() and (u[~mask] == 5.0).all()


class TestValidateAndReport:

    def _cr(self, tmp_path):
        acc = _make_toy_acc()
        engine = ConstraintEngine(acc, storage_dir=str(tmp_path), sigma_a_cv_min=0.0,
                                  sigma_a_abs_floor=0.0, sigma_c_cv_min=0.0,
                                  sigma_c_abs_floor=0.0, nodata_anchor_cv=0.0)
        engine.register(MassBalanceBuilder())
        cr = engine.run(_make_toy_agg_result(acc), timesteps=["2020", "2021"],
                        persist=False)
        return acc, cr

    def test_validate_logs_nothing(self, tmp_path, caplog):
        acc, cr = self._cr(tmp_path)
        with caplog.at_level(logging.DEBUG):
            caplog.clear()
            validate(cr, acc)
        assert caplog.records == []

    def test_report_never_raises_on_what_validate_refuses(self, tmp_path):
        acc, cr = self._cr(tmp_path)
        cr.l[0], cr.u[0] = 5.0, 1.0
        with pytest.raises(ValueError, match="u < l"):
            validate(cr, acc)
        assert isinstance(report(cr, acc), int)
