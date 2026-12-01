"""
test_uncprop_stats_diag.py
==========================
Tests for :class:`pysuto.diag.stats.UncPropStatsDiagnostic` — the Stage-5 edge
frame (posterior contraction κ, defect z, weight, prior class, κ–z quadrant,
bound-active flag) and its aggregates.

Synthetic stubs only: 6 edges over two years (1995: e0–e2, 1996: e3–e5) on the
block path (year-local arrays over ``cols_t``). Every number is hand-checkable:

    σ_a  = [2, 1, 1 | 2, 1, 1]          σ_a* = [1, 1, 0.5 | 2, 0, 1]
    κ    = [0.75, 0, 0.75 | 0, 1, 0]
    a_prior = [10, 4, 0 | 6, 5, 1]      a*   = [2, 4.5, 3 | 6, 0, 9]
    z    = [−4, 0.5, 3 | 0, −5, 8]
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from pysuto._conditioning import Conditioning
from pysuto.diag.stats import UncPropStatsDiagnostic
from pysuto.diag.stats.uncprop import classify_priors, quadrant
from pysuto.uncprop import PeriodDiagnostics, UncPropConfig


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

def _cr(sigma_a=(2, 1, 1, 2, 1, 1)):
    """ConstraintRun stub: lower-bound rows on e1 and e4, one mass balance."""
    G = sp.csr_matrix(np.array([
        [0, -1, 0, 0,  0, 0],      # bound/lower on e1 (1995)
        [0,  0, 0, 0, -1, 0],      # bound/lower on e4 (1996)
        [1, -1, 0, 0,  0, 0],      # mass balance (1995)
    ], dtype=float))
    return SimpleNamespace(
        G        = G,
        row_meta = pd.DataFrame({
            "type":    ["bound", "bound", "massbal"],
            "variant": ["lower", "lower", "massbal"],
            "time":    ["1995", "1996", "1995"],
        }),
        a0      = np.array([10, 4, 0, 6, 5, 1], dtype=float),
        sigma_a = np.asarray(sigma_a, dtype=float),
        l       = np.zeros(6),
        u       = np.array([100, 100, 100, 0, 100, 100], dtype=float),   # e3 zero-pinned
    )


def _diag(n_rows_kept=0, n_bound_active=0):
    return PeriodDiagnostics(
        trace_prior=0.0, trace_post=0.0, max_resid_hard=0.0, psd_min_diag=0.0, kappa_max=0.0,
        n_bound_active=n_bound_active, n_bands_binding=0, n_hard_dependent=0,
        n_rows_kept=n_rows_kept, n_scale_totals_left_out=0, n_forced_pinned=0,
        n_forced_free=0)


def _ts(sigma_a_star, **kw):
    """A year of a persisted uncprop run: the active set defaults to nothing pinned,
    no lower-bound row and every row kept."""
    n = len(sigma_a_star)
    return SimpleNamespace(**{
        "sigma_a_star": sigma_a_star, "bound_active": np.zeros(n, dtype=bool),
        "lower_bound": np.full(n, np.nan), "keep": np.ones(3, dtype=bool),
        "diagnostics": _diag(), **kw})


def _unc():
    ts = {
        "1995": _ts(sigma_a_star=np.array([1.0, 1.0, 0.5]),
                                lower=np.array([0.0, 2.5, 2.0]),
                                upper=np.array([4.0, 6.5, 4.0]),
                                cols_t=np.array([0, 1, 2]),
                                bound_active=np.array([False, False, False])),
        "1996": _ts(sigma_a_star=np.array([2.0, 0.0, 1.0]),
                                lower=np.array([2.0, 0.0, 7.0]),
                                upper=np.array([10.0, 0.0, 11.0]),
                                cols_t=np.array([3, 4, 5]),
                                bound_active=np.array([False, True, False])),
    }
    return SimpleNamespace(method="kalman", alpha=0.05, per_timestep=ts)


def _opt():
    return {
        "1995": SimpleNamespace(F_opt=np.array([2.0, 4.5, 3.0]),
                                a_prior=np.array([10.0, 4.0, 0.0]),
                                cols_t=np.array([0, 1, 2])),
        "1996": SimpleNamespace(F_opt=np.array([6.0, 0.0, 9.0]),
                                a_prior=np.array([6.0, 5.0, 1.0]),
                                cols_t=np.array([3, 4, 5])),
    }


class _Log:
    def __init__(self, df):
        self._df = df

    def as_dataframe(self):
        return self._df


def _imp():
    log = pd.DataFrame({
        "edge_id":    [1, 2, 3, 4, 5],
        "imputer_id": ["network", "flat_prior", "flat_prior", "network", "trade"],
        "method":     ["network_forward", "flat_prior_noisy_zero", "flat_prior_noisy_zero",
                       "network_stripping", "trade_seed"],
    })
    return SimpleNamespace(coverage=np.array([1, 0, 0, 0, 0, 0], dtype=bool),
                           imputation_log=_Log(log))


class _Acc:
    edge_template_code = np.array([7, 8, 9, 7, 8, 9])

    @property
    def edge_meta(self):
        return pd.DataFrame({
            "edge_id":     list(range(6)),
            "time":        ["1995"] * 3 + ["1996"] * 3,
            "valuation":   ["Mass", "Mass", "CC"] * 2,
            "from_sector": ["Mining", "Conc", "Conc"] * 2,
            "from_region": ["A", "A", "B"] * 2,
            "to_sector":   ["Conc", "Smelt", "Smelt"] * 2,
            "to_region":   ["A", "B", "B"] * 2,
        })


@pytest.fixture
def frame():
    d = UncPropStatsDiagnostic(_unc(), _opt(), _cr(), _Acc(), imp_result=_imp())
    return d.edge_frame().set_index(["year", "edge_id"])


# ---------------------------------------------------------------------------
# Edge frame values
# ---------------------------------------------------------------------------

def test_kappa_is_one_minus_variance_ratio(frame):
    np.testing.assert_allclose(frame["kappa"].to_numpy(),
                               [0.75, 0.0, 0.75, 0.0, 1.0, 0.0], rtol=1e-12)


def test_z_is_standardised_defect(frame):
    np.testing.assert_allclose(frame["z"].to_numpy(),
                               [-4.0, 0.5, 3.0, 0.0, -5.0, 8.0], rtol=1e-12)


def test_weight_keeps_deleted_and_inflated_edges(frame):
    # e0 deleted 10 → 2 keeps 10; e2 inflated 0 → 3 keeps 3; e4 deleted to 0 keeps 5
    np.testing.assert_allclose(frame["weight"].to_numpy(),
                               [10.0, 4.5, 3.0, 6.0, 5.0, 9.0], rtol=1e-12)


def test_quadrants_with_inclusive_cuts(frame):
    assert list(frame["quadrant"]) == [
        "overruled", "prior-carried", "confirmed",          # e2: |z| = 3 is not > 3
        "prior-carried", "overruled", "unexplained move",
    ]


def test_quadrant_kappa_cut_is_inclusive():
    assert list(quadrant([0.5, 0.4999], [0.0, 0.0])) == ["confirmed", "prior-carried"]


def test_bound_active_is_stage5s_persisted_mask(frame):
    np.testing.assert_array_equal(frame["bound_active"].to_numpy(),
                                  [False, False, False, False, True, False])


def test_a_run_without_the_persisted_active_set_is_refused():
    unc = _unc()
    unc.per_timestep["1996"].lower_bound = None                     # written before #256
    with pytest.raises(ValueError, match="re-run Stage 5"):
        UncPropStatsDiagnostic(unc, _opt(), _cr())


def test_the_lower_bounds_are_the_persisted_ones_scattered_through_cols_t():
    unc = _unc()
    unc.per_timestep["1995"].lower_bound = np.array([np.nan, 2.0, 0.0])
    unc.per_timestep["1996"].lower_bound = np.array([np.nan, 0.5, np.nan])
    got = UncPropStatsDiagnostic(unc, _opt(), _cr())._lower_bounds()
    np.testing.assert_array_equal(got, [np.nan, 2.0, 0.0, np.nan, 0.5, np.nan])


def test_prior_classes(frame):
    assert list(frame["prior_class"]) == [
        "from a feed", "imputed", "flat", "zero-pinned", "flat", "imputed",
    ]


def test_persisted_bands_and_edge_meta_carried(frame):
    np.testing.assert_allclose(frame["lower"].to_numpy(), [0, 2.5, 2, 2, 0, 7], rtol=1e-12)
    np.testing.assert_array_equal(frame["identity"].to_numpy(), [7, 8, 9, 7, 8, 9])
    assert frame.loc[("1995", 2), "label"] == "Conc|B→Smelt|B|CC"


# ---------------------------------------------------------------------------
# Fallbacks and conditioning
# ---------------------------------------------------------------------------

def test_without_imp_and_acc_every_edge_is_one_class_and_valuation():
    f = UncPropStatsDiagnostic(_unc(), _opt(), _cr()).edge_frame()
    assert set(f["prior_class"]) == {"all"}
    assert set(f["valuation"]) == {"all"}
    np.testing.assert_array_equal(f["identity"].to_numpy(), [0, 1, 2, 3, 4, 5])


def test_sigma_a_is_conditioned_with_the_given_floor():
    cr = _cr(sigma_a=(0.1, 1, 1, 2, 1, 1))
    f = UncPropStatsDiagnostic(_unc(), _opt(), cr,
                               config=UncPropConfig(conditioning=Conditioning(
                                   sigma_a_floor_abs=0.5))).edge_frame()
    assert f.loc[f["edge_id"] == 0, "sigma_a"].item() == pytest.approx(0.5)


def test_legacy_full_length_arrays_cover_every_edge():
    unc = SimpleNamespace(alpha=0.05, per_timestep={"1995": SimpleNamespace(
        sigma_a_star=np.ones(6), lower=np.zeros(6), upper=np.ones(6), cols_t=None,
        bound_active=np.zeros(6, dtype=bool), lower_bound=np.full(6, np.nan),
        keep=np.ones(3, dtype=bool), diagnostics=_diag())})
    opt = {"1995": SimpleNamespace(F_opt=np.arange(6, dtype=float), a_prior=None,
                                   cols_t=None)}
    f = UncPropStatsDiagnostic(unc, opt, _cr()).edge_frame()
    np.testing.assert_array_equal(f["edge_id"].to_numpy(), np.arange(6))
    np.testing.assert_allclose(f["a_prior"].to_numpy(), _cr().a0, rtol=1e-12)


def test_missing_opt_year_raises():
    with pytest.raises(KeyError, match="1996"):
        UncPropStatsDiagnostic(_unc(), {"1995": _opt()["1995"]}, _cr())


def test_a_feed_covered_edge_is_never_zero_pinned():
    log = pd.DataFrame({"edge_id": [1], "imputer_id": ["trade"], "method": ["trade_seed"]})
    out = classify_priors(np.array([True, False]), log, np.zeros(2), np.zeros(2))
    assert list(out) == ["from a feed", "zero-pinned"]


def test_misaligned_partitions_raise():
    opt = _opt()
    opt["1996"].cols_t = np.array([3, 5, 4])
    with pytest.raises(ValueError, match="1996"):
        UncPropStatsDiagnostic(_unc(), opt, _cr()).edge_frame()


def test_classify_priors_raises_on_an_unclassified_edge():
    log = pd.DataFrame({"edge_id": [1], "imputer_id": ["trade"], "method": ["trade_seed"]})
    with pytest.raises(ValueError, match="1 edge"):
        classify_priors(np.array([True, False, False]), log,
                        np.zeros(3), np.full(3, 10.0))


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------

def test_trace_contraction_per_year():
    d = UncPropStatsDiagnostic(_unc(), _opt(), _cr())
    tc = d.trace_contraction(d.edge_frame())
    assert tc["1995"] == pytest.approx(1 - 2.25 / 6)
    assert tc["1996"] == pytest.approx(1 - 5 / 6)


def test_standardised_shift_and_its_calibration_set(frame):
    """z/√κ wherever κ > 0; calibrated = not bound-active, κ ≥ 0.01, not flat —
    only e0 here (e1, e3, e5 have κ = 0, e2 is flat, e4 bound-active and flat)."""
    assert frame.loc[("1995", 0), "std_shift"] == pytest.approx(-4 / np.sqrt(0.75))
    assert frame.loc[("1996", 4), "std_shift"] == pytest.approx(-5.0)
    assert np.isnan(frame.loc[("1995", 1), "std_shift"])
    np.testing.assert_array_equal(frame["calibrated"].to_numpy(), [True] + [False] * 5)


def test_calibration_shares_and_quantiles_per_class_and_valuation():
    f = pd.DataFrame({
        "valuation":   ["CC"] * 5 + ["Mass"] * 2,
        "prior_class": ["imputed"] * 4 + ["flat"] + ["imputed"] * 2,
        "std_shift":   [0.5, -4.0, 1.0, 10.0, 0.0, 2.0, -3.5],
        "calibrated":  [True, True, True, False, False, True, True],
        "weight":      [1.0, 3.0, 6.0, 100.0, 5.0, 2.0, 2.0],
    })
    cal = UncPropStatsDiagnostic.calibration(f, birge_ratio=4.0) \
                                .set_index(["valuation", "prior_class"])
    cc = cal.loc[("CC", "imputed")]
    assert (cc["n_edge_years"], cc["n_calibrated"]) == (4, 3)
    assert cc["weight_kt"] == pytest.approx(10.0)
    assert cc["share_gt3"] == pytest.approx(1 / 3)
    assert cc["share_gt3_weighted"] == pytest.approx(0.3)
    assert (cc["q50_abs"], cc["max_abs"]) == (pytest.approx(1.0), pytest.approx(4.0))
    assert cc["share_gt3_birge"] == 0.0                  # |z/√κ| > 3·√4 = 6
    flat = cal.loc[("CC", "flat")]
    assert flat["n_calibrated"] == 0 and np.isnan(flat["share_gt3"])
    mass = cal.loc[("Mass", "imputed")]
    assert mass["share_gt3"] == pytest.approx(0.5)
    assert mass["share_gt3_weighted"] == pytest.approx(0.5)


def test_contraction_summary_sums_weight_per_cell():
    d = UncPropStatsDiagnostic(_unc(), _opt(), _cr(), _Acc(), imp_result=_imp())
    s = d.contraction_summary(d.edge_frame()).set_index(
        ["year", "valuation", "prior_class", "quadrant"])
    assert s.loc[("1996", "Mass", "flat", "overruled"), "weight_kt"] == pytest.approx(5.0)
    assert s.loc[("1996", "Mass", "flat", "overruled"), "n_edges"] == 1
    assert s["n_edges"].sum() == 6
    assert s["weight_kt"].sum() == pytest.approx(37.5)


def test_contraction_by_category_weights_every_edge_and_medians_the_unpinned():
    f = pd.DataFrame({
        "valuation":    ["CC", "CC", "CC", "CC"],
        "from_sector":  ["Conc"] * 4,
        "to_sector":    ["Smelt"] * 4,
        "weight":       [1.0, 3.0, 6.0, 10.0],
        "kappa":        [0.2, 0.6, 1.0, 1.0],
        "bound_active": [False, False, True, True],
    })
    c = UncPropStatsDiagnostic.contraction_by_category(f).set_index("category")
    r = c.loc["Conc→Smelt CC"]
    assert r["valuation"] == "CC"
    assert (r["n_edge_years"], r["n_pinned"]) == (4, 2)
    assert r["pinned_share"] == pytest.approx(0.5)
    assert r["weight_kt"] == pytest.approx(20.0)
    # (0.2·1 + 0.6·3 + 1·6 + 1·10) / 20, the pinned edges included
    assert r["kappa_weighted"] == pytest.approx(0.9)
    # median of the unpinned [0.2, 0.6]
    assert r["kappa_median"] == pytest.approx(0.4)


def test_contraction_by_category_separates_valuations_and_leaves_out_nonfinite_kappa():
    f = pd.DataFrame({
        "valuation":    ["Mass", "CC", "CC"],
        "from_sector":  ["Mine", "Mine", "Mine"],
        "to_sector":    ["Ore", "Ore", "Ore"],
        "weight":       [2.0, 4.0, 4.0],
        "kappa":        [0.5, np.nan, 0.8],
        "bound_active": [False, False, True],
    })
    c = UncPropStatsDiagnostic.contraction_by_category(f)
    # sorted by valuation, then category
    assert list(c["category"]) == ["Mine→Ore CC", "Mine→Ore Mass"]
    cc = c.set_index("category").loc["Mine→Ore CC"]
    # the NaN-κ edge-year is left out of the counts and the statistics
    assert (cc["n_edge_years"], cc["n_pinned"]) == (1, 1)
    assert cc["weight_kt"] == pytest.approx(4.0)
    assert cc["kappa_weighted"] == pytest.approx(0.8)
    # every edge-year pinned: no median
    assert np.isnan(cc["kappa_median"])
    mass = c.set_index("category").loc["Mine→Ore Mass"]
    assert mass["kappa_median"] == pytest.approx(0.5)
    with pytest.raises(KeyError, match="from_sector"):
        UncPropStatsDiagnostic.contraction_by_category(f.drop(columns="from_sector"))


# ---------------------------------------------------------------------------
# The review's U5 findings (#285): guards on the Birge ratio and the prior
# ---------------------------------------------------------------------------

def _with_counts(n_rows_kept):
    """``_unc()`` with Stage 5's active-set counts and a ConstraintRun that has no
    soft rows to read, so ``birge()`` runs on the stubs."""
    unc = _unc()
    for ts in unc.per_timestep.values():
        ts.diagnostics = _diag(n_rows_kept=n_rows_kept)
    cr = _cr()
    cr.timestep_data = {}
    cr.row_meta = cr.row_meta.assign(sense=["le", "le", "eq"], is_hard=True)
    return unc, cr


def test_classify_priors_raises_on_an_edge_id_outside_the_edge_range():
    log = pd.DataFrame({"edge_id": [9], "imputer_id": ["network"], "method": ["x"]})
    with pytest.raises(ValueError, match="outside"):
        classify_priors(np.ones(3, dtype=bool), log, np.zeros(3), np.ones(3))


def test_a_warm_run_without_its_a_prior_cannot_take_a0_for_the_prior():
    opt = _opt()
    del opt["1995"].a_prior
    with pytest.raises(ValueError, match="prior_mode='warm'"):
        UncPropStatsDiagnostic(_unc(), opt, _cr(), config=UncPropConfig(prior_mode="warm")) \
            .edge_frame()
    cold = UncPropStatsDiagnostic(_unc(), opt, _cr(), config=UncPropConfig(prior_mode="cold"))
    np.testing.assert_array_equal(cold.edge_frame().query("year == '1995'")["a_prior"],
                                  [10.0, 4.0, 0.0])


def test_the_birge_ratio_is_undefined_without_degrees_of_freedom():
    unc, cr = _with_counts(0)
    with pytest.raises(ValueError, match="degrees of freedom"):
        UncPropStatsDiagnostic(unc, _opt(), cr).birge()
