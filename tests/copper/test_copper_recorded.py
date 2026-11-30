"""test_copper_recorded.py
=====================
Copper's sidecars record the knob values the case's two hand-written ``stage_config``
hooks returned: ``Section.recorded`` plus the ``extra_config`` hooks derive those
dicts and record the knobs the hooks left out (#258).
"""

from __future__ import annotations

from types import SimpleNamespace

import copper_case  # noqa: F401  (puts scripts/ on sys.path, #189)
import copper

IMP = {
    "q": 3.0, "alpha_min": 0.05, "cascade_max_iter": 10,
    "cascade_order": ["trade", "network", "conc", "ore_grade"],
    "flat_mode": "noisy_zero", "outlier_leg_k": 3.0, "outlier_leg_cv": 5.0,
    "outlier_ref": "production+imports", "unclosed_sectors": ["Matte", "Anode"],
    "unclosed_cv": None, "unclosed_k": 0.5,
    "leg_sigma_a_ref": {"Anode": 0.213367, "Cathode": 0.26827266,
                        "Concentrate": 10.26, "Matte": 0.2225045},
    "leg_sigma_gamma": 0.5, "leg_sigma_cv_cap": 1.0, "flat_sigma_high": 1000000.0,
    "flat_default_cv": None,
    "time": {"window": 3, "min_obs": 2, "gap_inflation": 1.05, "method": "linear",
             "interpolate_only": True, "scope_same_region": True},
    "stock_sectors": ["MESC", "USC"], "stock_seed_cv": 0.01, "stock_seed_abs_floor": 0.3,
    "effless_stock_sigma": 0.0, "stock_share_scale_abs_floor": 100.0,
}
CONST = {
    "sigma_a_cv_min": 0.001, "sigma_a_abs_floor": 1e-06, "sigma_c_cv_min": 0.01,
    "sigma_c_abs_floor": 0.001, "prior_box_k": None, "nodata_anchor_cv": 0.05,
    "nodata_anchor_exclude": ["CO", "Mining", "Ore", "WR", "Tailings", "Slag", "PSC"],
    "nodata_anchor_data_aware": ["CO", "Mining", "Ore", "WR", "Tailings"],
    "nodata_anchor_grade_region_years": 7, "pin_flat_prior_zeros": True,
    "ratio_sigma_rel_floor": 0.02, "ratio_scale_abs_floor": 100.0,
    "stock_bounds_scale_abs_floor": 0.1, "ore_grade_basis": "in-situ (ADR 0015)",
    "fabricated_anchor_cv": 0.01, "feed_share_observed": 0.5,
    "stock_bounds_mode": "soft", "stock_bounds_skip_reported": True,
    "scrap_share_mode": "hard", "scrap_level_anchor": True,
    "massbal_mask": "massbal_scope", "enforce_lower_bounds": True,
    "stripping_ratio_hard": True,
}


def _derived(section, ctx):
    out = section.recorded()
    out.update(section.extra_config(ctx))
    return out


IMP_ADDED = {
    "p": 1.3, "min_flow_kt": 0.01, "network_cv_cap": 1.5, "flat_cv_lo_supply": 0.04,
    "flat_cv_hi_supply": 0.3, "flat_cv_lo_use": 0.2, "flat_cv_hi_use": 0.5,
}
CONST_ADDED = {
    "p": 1.3, "anchor_cv": 0.01, "unclosed_sectors": ["Matte"],
    "unclosed_anchor_cv": None, "scale_total_abs_floor": 0.3,
    "pin_exclude_sectors": ["CO", "Mining", "Ore", "WR", "Tailings", "Slag", "PSC"],
    "diag_plot": True,
}


def test_copper_records_the_knobs_its_hooks_returned_and_every_other_knob():
    ctx = SimpleNamespace(case=copper.CASE, n_anchor_exempt=7)
    assert _derived(copper.CASE.imp, ctx) == {**IMP, **IMP_ADDED}
    assert _derived(copper.CASE.const, ctx) == {**CONST, **CONST_ADDED}
