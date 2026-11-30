"""test_copper_recorded.py
=======================
Copper's imp and const sidecars record the keys below, and every other knob of the two
sections, from ``Section.recorded`` plus the case's ``extra_config`` hooks.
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


def _imp_added(sec):
    return {"p": sec.P_PROP, "min_flow_kt": sec.MIN_FLOW_KT,
            "network_cv_cap": sec.NETWORK_CV_CAP,
            "flat_cv_lo_supply": sec.FLAT_CV_LO_SUPPLY,
            "flat_cv_hi_supply": sec.FLAT_CV_HI_SUPPLY,
            "flat_cv_lo_use": sec.FLAT_CV_LO_USE, "flat_cv_hi_use": sec.FLAT_CV_HI_USE}


def _const_added(sec):
    return {"p": sec.P_PROP, "anchor_cv": sec.ANCHOR_CV,
            "unclosed_sectors": list(sec.UNCLOSED_SECTORS),
            "unclosed_anchor_cv": sec.UNCLOSED_ANCHOR_CV,
            "scale_total_abs_floor": sec.SCALE_TOTAL_ABS_FLOOR,
            "pin_exclude_sectors": list(sec.PIN_EXCLUDE_SECTORS),
            "diag_plot": sec.DIAG_PLOT}


def test_copper_records_its_hook_keys_and_every_other_knob():
    case = copper.CASE
    ctx = SimpleNamespace(case=case, n_anchor_exempt=7)
    assert case.imp.stage_config(ctx) == {**IMP, **_imp_added(case.imp)}
    assert case.const.stage_config(ctx) == {**CONST, **_const_added(case.const)}


def test_the_flat_prior_keys_follow_the_active_flat_mode():
    case = copper.CASE.with_knobs("imp", {"FLAT_MODE": "magnitude_aware"})
    cfg = case.imp.stage_config(SimpleNamespace(case=case))
    assert cfg["flat_mode"] == "magnitude_aware"
    assert cfg["flat_sigma_high"] is None
    assert cfg["flat_default_cv"] == case.imp.FLAT_DEFAULT_CV
    assert IMP["flat_mode"] == "noisy_zero" and IMP["flat_default_cv"] is None
