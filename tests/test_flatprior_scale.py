"""
test_flatprior_scale.py
=======================
Level 3 of the ``FlatPriorImputer`` scale cascade is the median of the edge's own
valuation, so a Mass edge never takes a scale from CC flows (or the reverse).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pysuto.impute import run_imputer
from pysuto.impute.flat_prior import FlatPriorImputer


class _Bounds:
    def __init__(self, n: int):
        self.l = np.zeros(n, dtype=float)
        self.u = np.full(n, 1e12, dtype=float)


class _Acc:
    """Edges 0-2 Mass, 3-5 CC, 6 Other; every edge has its own sector, so no edge
    shares a level-1 or level-2 group with another and a missing one reaches level 3."""

    def __init__(self):
        self.id = "scale_test"
        self.n_edges = 7
        self.bounds = _Bounds(7)
        self.node_index = pd.DataFrame(
            {"sector": [f"S{i}" for i in range(14)],
             "entity": ["Process"] * 14, "region": ["A"] * 14},
            index=range(14),
        )
        self.edge_index = pd.DataFrame(
            {"edge_id":   range(7),
             "from_id":   [0, 2, 4, 6, 8, 10, 12],
             "to_id":     [1, 3, 5, 7, 9, 11, 13],
             "time":      ["2020"] * 7,
             "valuation": ["Mass", "Mass", "Mass", "CC", "CC", "CC", "Other"]}
        )
        self.masks = {"supply": np.ones(7, dtype=bool)}


def _run(f):
    acc = _Acc()
    imp = FlatPriorImputer(cv_by_mask={"supply": (0.5, 0.5)}, default_cv=0.5,
                           acc_struct=acc)
    imp.attach(type("Agg", (), {"coverage": np.ones(7, dtype=bool)})())
    sigma = np.full(7, np.nan)
    sigma[np.isfinite(f)] = 1.0
    run_imputer(imp, f, sigma, 0, acc)
    return sigma


def test_level_three_is_the_median_of_the_own_valuation():
    f = np.array([1000.0, np.nan, 3000.0, 1.0, np.nan, 3.0, np.nan])
    sigma = _run(f)
    assert sigma[1] == pytest.approx(0.5 * 2000.0, rel=1e-12)    # Mass median
    assert sigma[4] == pytest.approx(0.5 * 2.0, rel=1e-12)       # CC median


def test_a_valuation_without_a_finite_nonzero_value_gets_the_unit_scale():
    f = np.array([1000.0, np.nan, 3000.0, 1.0, np.nan, 3.0, np.nan])
    sigma = _run(f)
    assert sigma[6] == pytest.approx(0.5 * 1.0, rel=1e-12)
