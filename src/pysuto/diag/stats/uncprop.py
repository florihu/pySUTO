"""
uncprop.py
==========
``UncPropStatsDiagnostic`` — the all-years edge frame behind the Stage-5
``UncPropDiag`` figures, and its per-quadrant summary table.

One row per edge × year of a persisted ``UncPropResult``, joined to the opt run's
``a*`` and prior and to the const run's σ_a. Vocabulary follows GLOSSARY.md:

* ``sigma_a``      — the prior σ **conditioned** with the rules Stage 5 (and the
  QP) applied (:meth:`pysuto._conditioning.Conditioning.prior_of`), so ``kappa`` and
  ``z`` are the numbers the posterior was computed from;
* ``kappa``        — **posterior contraction** ``1 − σ_a*² / σ_a²``;
* ``z``            — the standardised **defect** ``(a* − a_prior) / σ_a``;
* ``weight``       — ``max(|a_prior|, |a*|)`` in kt: keeps both a deleted edge
  (``a* ≈ 0``) and an inflated zero seed (``a_prior = 0``) visible;
* ``prior_class``  — **prior class** (from a feed / imputed / flat / zero-pinned, i.e.
  ``l = u = 0`` on a no-data edge, ADR 0013),
  ``"all"`` when no imputation run is supplied;
* ``quadrant``     — prior-carried / confirmed / overruled / unexplained move,
  cut at :data:`KAPPA_CUT` and :data:`Z_CUT`;
* ``bound_active`` — the edges Stage 5 pinned (σ_a* = 0) because their lower
  bound binds at ``a*``, read from the persisted active set;
* ``std_shift``    — the **standardised shift** ``z/√κ`` (NaN where κ = 0): under
  the active-set linearisation ``a* − a_prior ~ N(0, σ_a²·κ)``, so it is
  N(0, 1) when σ is right;
* ``calibrated``   — the edge-years the calibration reads: not bound-active,
  ``κ ≥`` :data:`CALIB_KAPPA_MIN` and not of prior class ``flat`` (a prior with
  no information of its own, up to σ_a = 1e6, has ``z ≈ 0`` by construction).

Calibration: :meth:`UncPropStatsDiagnostic.calibration` tabulates the tail
share ``|z/√κ| > 3`` (N(0, 1) expects :data:`CALIB_EXPECTED_SHARE`) and the
quantiles :data:`CALIB_QUANTILES` of ``|z/√κ|`` per valuation × prior class;
:meth:`~UncPropStatsDiagnostic.birge` the **Birge ratio** ``R = Σz²/dof`` per year
and over the run, where ``Σz²`` is the QP objective at ``a*`` (edge defects plus
soft-row residuals, as in SolverDiag's objective decomposition) and ``dof`` the
active-set problem's independent constraints (Stage 5's ``n_rows_kept`` +
``n_scale_totals_left_out`` + the bound-active edges whose prior is off the bound);
:meth:`~UncPropStatsDiagnostic.birge_interval` the Birge-scaled interval
``a* ± z_α·√R·σ_a*`` beside the stored one. On a scale-total ablation run
(``exclude_scale_totals`` in the config) ``z`` comes from the full fit but
``κ`` from the reduced ``S(t)``, so ``z/√κ`` is not N(0, 1) there and the
calibration and the Birge interval are not produced; the Birge ratio still is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from pysuto.constraints.naming import soft_row_mask
from pysuto.logging import get_logger
from pysuto.uncprop import UncPropConfig, require_active_set, z_alpha

logger = get_logger("pysuto.diag.stats.uncprop")

# Quadrant cuts (GLOSSARY.md "Prior-carried / confirmed / overruled / unexplained move").
KAPPA_CUT   = 0.5
Z_CUT       = 3.0

# Calibration of the shifts (#87): below CALIB_KAPPA_MIN, z/√κ is the ratio of two
# numbers near zero; under N(0, 1) a share CALIB_EXPECTED_SHARE lies beyond Z_CUT.
CALIB_KAPPA_MIN       = 0.01
CALIB_EXPECTED_SHARE  = float(2.0 * norm.sf(Z_CUT))
CALIB_QUANTILES       = (0.5, 0.9, 0.99)
_CALIB_EXCLUDED_CLASS = "flat"


def quantile_label(q: float) -> str:
    """The name of the ``q`` quantile (``q50``)."""
    return f"q{q * 100:g}"


def quantile_column(q: float) -> str:
    """The calibration-table column of the ``q`` quantile of ``|z/√κ|`` (``q50_abs``)."""
    return f"{quantile_label(q)}_abs"

QUADRANTS     = ["prior-carried", "confirmed", "overruled", "unexplained move"]
PRIOR_CLASSES = ["from a feed", "imputed", "flat", "zero-pinned"]

# imputation_log rows whose prior carries no information of its own: the flat
# prior (anchored or not) and the fabricated waste-rock satellite (ADR 0038).
_FLAT_IMPUTER_IDS = ("flat_prior",)
_FLAT_METHODS     = ("network_stripping",)

_EDGE_META_COLS = ["from_id", "to_id", "from_sector", "from_region", "from_entity",
                   "to_sector", "to_region", "to_entity", "valuation"]


def classify_priors(coverage, imputation_log: pd.DataFrame, l, u) -> np.ndarray:
    """The **prior class** of every edge, as an ``(E,)`` object array.

    Precedence: from a feed (``coverage``) → zero-pinned (a no-data edge with
    ``l == u == 0``) → flat (``imputer_id`` in the flat set or ``method`` in the
    satellite set) → imputed (any other ``imputation_log`` entry). An edge none
    of these reach raises ``ValueError``: the four classes cover every edge.
    """
    coverage = np.asarray(coverage, dtype=bool)
    l, u = np.asarray(l, dtype=float), np.asarray(u, dtype=float)
    E = coverage.size
    out = np.full(E, "", dtype=object)

    log = imputation_log.drop_duplicates("edge_id", keep="last")
    ids = log["edge_id"].to_numpy(dtype=np.int64)
    if ids.size and (ids.min() < 0 or ids.max() >= E):
        raise ValueError(f"imputation_log edge_id outside [0, {E})")
    flat = (log["imputer_id"].isin(_FLAT_IMPUTER_IDS)
            | log["method"].isin(_FLAT_METHODS)).to_numpy()
    out[ids[~flat]] = "imputed"
    out[ids[flat]]  = "flat"
    out[(l == 0.0) & (u == 0.0) & ~coverage] = "zero-pinned"
    out[coverage]   = "from a feed"

    missing = int((out == "").sum())
    if missing:
        raise ValueError(
            f"{missing} edge(s) are neither feed-covered, imputed nor zero-pinned — "
            "the prior classes must cover every edge"
        )
    return out


def quadrant(kappa, z) -> np.ndarray:
    """The κ–z quadrant of each edge-year (``""`` where κ or z is NaN)."""
    kappa, az = np.asarray(kappa, dtype=float), np.abs(np.asarray(z, dtype=float))
    informed, moved = kappa >= KAPPA_CUT, az > Z_CUT
    out = np.where(informed, np.where(moved, "overruled", "confirmed"),
                             np.where(moved, "unexplained move", "prior-carried"))
    out = out.astype(object)
    out[np.isnan(kappa) | np.isnan(az)] = ""
    return out


class UncPropStatsDiagnostic:
    """The all-years Stage-5 edge frame and its quadrant summary.

    Parameters
    ----------
    uncprop_result : UncPropResult
        ``per_timestep[t]`` carries ``sigma_a_star`` / ``lower`` / ``upper`` —
        year-local over ``cols_t``.
    opt_results : dict[str, OptimResult]
        The opt run Stage 5 propagated: ``F_opt`` and ``a_prior`` (year-local
        over ``cols_t``).
    constraint_run : ConstraintRun
        Supplies ``a0`` / ``sigma_a`` (conditioned here), ``l`` / ``u``,
        ``row_meta`` and ``G`` (lower-bound rows).
    acc_struct : AccountingStructure, optional
        Supplies ``edge_meta`` (endpoints, valuation) and ``edge_template_code``
        (cross-year identity). ``None`` gives valuation ``"all"`` and the edge column
        as identity.
    imp_result : AggregationResult, optional
        The imputation run behind the const run: ``coverage`` and
        ``imputation_log.as_dataframe()``. ``None`` gives prior class ``"all"``.
    config : UncPropConfig, optional
        What Stage 5 applied (:meth:`~pysuto.uncprop.UncPropConfig.from_stage_config`
        of the uncprop sidecar); ``None`` takes the record's defaults.

    Raises
    ------
    ValueError
        If the result lacks each year's persisted active set (``bound_active``,
        ``lower_bound``, ``keep``), as on a run from before they were stored: the diag
        reads them and never recomputes them.
    """

    def __init__(self, uncprop_result, opt_results, constraint_run, acc_struct=None,
                 imp_result=None, config=None) -> None:
        require_active_set(uncprop_result)
        self._unc   = uncprop_result
        self._opt   = {str(k): v for k, v in opt_results.items()}
        self._cr    = constraint_run
        self._acc   = acc_struct
        self._imp   = imp_result
        self._cfg   = config or UncPropConfig()
        self.years  = [str(t) for t in uncprop_result.per_timestep]
        missing = [y for y in self.years if y not in self._opt]
        if missing:
            raise KeyError(f"opt results lack the uncprop year(s) {missing}")
        self._frame_cache = None
        self._birge_cache = None
        self.ablation = self._cfg.exclude_scale_totals
        self.z_alpha = z_alpha(float(uncprop_result.alpha))

    # ------------------------------------------------------------------
    # Edge frame
    # ------------------------------------------------------------------

    def _sigma_a(self) -> np.ndarray:
        _, s = self._cfg.conditioning.prior_of(self._cr)
        return s

    def _prior_classes(self):
        if self._imp is None:
            return None
        return classify_priors(self._imp.coverage,
                               self._imp.imputation_log.as_dataframe(),
                               self._cr.l, self._cr.u)

    def edge_frame(self) -> pd.DataFrame:
        """Return one row per edge × uncprop year; the frame is cached.

        Returns
        -------
        pandas.DataFrame
            The all-years edge frame (columns in the module docstring).
        """
        if self._frame_cache is not None:
            return self._frame_cache

        sigma_a = self._sigma_a()
        classes = self._prior_classes()

        parts = []
        for t, ts in self._unc.per_timestep.items():
            y   = str(t)
            res = self._opt[y]
            cols = np.asarray(ts.cols_t, dtype=np.int64)
            if not np.array_equal(np.asarray(res.cols_t), cols):
                raise ValueError(
                    f"year {y}: the opt result's cols_t and the uncprop timestep's "
                    "cols_t differ — the two runs do not share one partition"
                )
            F = np.asarray(res.F_opt, dtype=float)
            a_post = F
            a_prior = np.asarray(res.a_prior, dtype=float)
            parts.append(pd.DataFrame({
                "edge_id":     cols,
                "year":         y,
                "a_prior":      a_prior,
                "a_post":       a_post,
                "sigma_a":      sigma_a[cols],
                "sigma_a_star": np.asarray(ts.sigma_a_star, dtype=float),
                "lower":        np.asarray(ts.lower, dtype=float),
                "upper":        np.asarray(ts.upper, dtype=float),
                "bound_active": np.asarray(ts.bound_active, dtype=bool),
            }))
        f = pd.concat(parts, ignore_index=True)

        s2 = f["sigma_a"].to_numpy() ** 2
        f["kappa"]  = 1.0 - f["sigma_a_star"].to_numpy() ** 2 / s2
        f["z"]      = (f["a_post"] - f["a_prior"]).to_numpy() / f["sigma_a"].to_numpy()
        f["weight"] = np.maximum(f["a_prior"].abs(), f["a_post"].abs())
        cols = f["edge_id"].to_numpy()
        f["prior_class"]  = classes[cols] if classes is not None else "all"
        f["quadrant"]     = quadrant(f["kappa"], f["z"])
        kappa = f["kappa"].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            f["std_shift"] = np.where(kappa > 0.0, f["z"].to_numpy() / np.sqrt(kappa), np.nan)
        f["calibrated"] = (~f["bound_active"].to_numpy() & (kappa >= CALIB_KAPPA_MIN)
                           & (f["prior_class"].to_numpy() != _CALIB_EXCLUDED_CLASS)
                           & np.isfinite(f["std_shift"].to_numpy()))

        em = getattr(self._acc, "edge_meta", None) if self._acc is not None else None
        if em is not None:
            em = em.reset_index(drop=True)
            for c in _EDGE_META_COLS:
                if c in em.columns:
                    f[c] = em[c].to_numpy()[cols]
            code = getattr(self._acc, "edge_template_code", None)
            f["identity"] = (np.asarray(code, dtype=np.int64)[cols]
                             if code is not None and len(code) == len(em) else cols)
        else:
            f["identity"] = cols
        if "valuation" not in f.columns:
            f["valuation"] = "all"
        f["label"] = self._labels(f)
        self._frame_cache = f
        return f

    @staticmethod
    def _labels(f: pd.DataFrame) -> np.ndarray:
        """``from_sector|from_region→to_sector|to_region|valuation`` (or the edge column)."""
        need = ["from_sector", "from_region", "to_sector", "to_region"]
        if not set(need) <= set(f.columns):
            return ("edge " + f["edge_id"].astype(str)).to_numpy()
        s = {c: f[c].astype(str) for c in need + ["valuation"]}
        return (s["from_sector"] + "|" + s["from_region"] + "→" + s["to_sector"] + "|"
                + s["to_region"] + "|" + s["valuation"]).to_numpy()

    # ------------------------------------------------------------------
    # Aggregates
    # ------------------------------------------------------------------

    @staticmethod
    def trace_contraction(frame: pd.DataFrame) -> pd.Series:
        """Return ``1 − Σσ_a*² / Σσ_a²`` per year over the frame's edges.

        Parameters
        ----------
        frame : pandas.DataFrame
            An :meth:`edge_frame`.

        Returns
        -------
        pandas.Series
            The trace contraction, indexed by year.
        """
        g = frame.assign(s2=frame["sigma_a"] ** 2, s2_star=frame["sigma_a_star"] ** 2) \
                 .groupby("year", sort=True)[["s2", "s2_star"]].sum()
        return 1.0 - g["s2_star"] / g["s2"]

    @staticmethod
    def calibration(frame: pd.DataFrame, birge_ratio: float = float("nan")) -> pd.DataFrame:
        """Return the calibration of the shifts per valuation × prior class.

        Columns: ``n_edge_years`` (the whole cell), ``n_calibrated`` and their Σ
        ``weight_kt``; over the calibrated edge-years, the share with
        ``|z/√κ| > 3`` (``share_gt3``; N(0, 1) expects ``CALIB_EXPECTED_SHARE``),
        the same share weighted by ``max(|a_prior|, |a*|)``, the quantiles
        ``CALIB_QUANTILES`` (columns named by ``quantile_column``) and ``max_abs`` of
        ``|z/√κ|``, and both shares beyond the Birge-scaled cut ``3·√R`` (NaN
        without ``birge_ratio``). A cell without a calibrated edge-year has NaN
        statistics.

        Parameters
        ----------
        frame : pandas.DataFrame
            An :meth:`edge_frame`.
        birge_ratio : float, default ``nan``
            The run's Birge ratio; NaN leaves the Birge-scaled shares NaN.

        Returns
        -------
        pandas.DataFrame
            One row per valuation × prior class.
        """
        cut_birge = Z_CUT * np.sqrt(birge_ratio)
        birge = np.isfinite(cut_birge)
        rows = []
        for (val, cls), d in frame.groupby(["valuation", "prior_class"], sort=True,
                                           observed=True):
            c = d[d["calibrated"].to_numpy(dtype=bool)]
            a = np.abs(c["std_shift"].to_numpy(dtype=float))
            w = c["weight"].to_numpy(dtype=float)
            q = (np.quantile(a, CALIB_QUANTILES) if a.size
                 else np.full(len(CALIB_QUANTILES), np.nan))
            rows.append({
                "valuation":                val,
                "prior_class":              cls,
                "n_edge_years":             len(d),
                "n_calibrated":             a.size,
                "weight_kt":                float(w.sum()),
                "share_gt3":                _share(a > Z_CUT),
                "share_gt3_weighted":       _share(a > Z_CUT, w),
                **{quantile_column(qq): v for qq, v in zip(CALIB_QUANTILES, q)},
                "max_abs":                  float(a.max()) if a.size else np.nan,
                "share_gt3_birge":          _share(a > cut_birge) if birge else np.nan,
                "share_gt3_birge_weighted": _share(a > cut_birge, w) if birge else np.nan,
            })
        return pd.DataFrame(rows)

    def birge(self) -> pd.DataFrame:
        """Return the **Birge ratio** ``R = Σz²/dof`` per year and over the run.

        The run-level row has ``year == "all"``; the frame is cached.

        ``zsq_edges`` sums ``z²`` over the year's edges (conditioned σ_a, the
        per-period prior the QP used); ``zsq_soft_rows`` sums the squared
        standardised residual ``(G·a* − c)/σ_c`` over its soft rows (``sense == "eq"``
        and not ``is_hard``, the QP's slack rows; σ_c conditioned as the QP did). Their sum
        ``zsq_total`` is the QP objective at ``a*``.

        ``dof = n_rows_kept + n_scale_totals_left_out + n_bound_active −
        n_bound_active_at_prior`` from Stage 5's per-year diagnostics. An ablation's
        left-out scale totals count, because ``a*`` was fitted with them. A
        bound-active edge whose prior already sits on its bound
        (``|a_prior − l| ≤ bind_tol``) does not: its
        ``a* = l = a_prior`` is zero by construction, not a draw
        (``n_bound_active_at_prior``). ``z_alpha`` and ``z_alpha_birge =
        z_alpha·√R`` are the half-widths of the raw and the Birge-scaled interval in
        units of ``σ_a*``; the latter is NaN on an ablation run.

        Returns
        -------
        pandas.DataFrame
            One row per year and one for the run, with the counts, ``zsq_*``, ``dof``,
            ``birge_ratio``, ``z_alpha`` and ``z_alpha_birge``.

        Raises
        ------
        ValueError
            If the run's degrees of freedom are not positive.
        """
        if self._birge_cache is not None:
            return self._birge_cache
        f = self.edge_frame()
        lb = self._lower_bounds()[f["edge_id"].to_numpy()]
        bind_tol = self._cfg.bind_tol
        with np.errstate(invalid="ignore"):
            at_prior = (f["bound_active"].to_numpy()
                        & (np.abs(f["a_prior"].to_numpy() - lb) <= bind_tol))
        g = f.assign(zsq=f["z"].to_numpy() ** 2, at_prior=at_prior).groupby("year")
        zsq_e, n_e, n_at = g["zsq"].sum(), g.size(), g["at_prior"].sum()
        soft_r = soft_row_mask(self._cr.row_meta)
        tdata  = {str(k): v for k, v in self._cr.timestep_data.items()}
        per_ts = {str(k): v for k, v in self._unc.per_timestep.items()}

        rows = []
        for y in self.years:
            res    = self._opt[y]
            rows_t = np.asarray(res.rows_t, dtype=np.int64)
            soft   = soft_r[rows_t]
            sc     = self._cfg.conditioning.sigma_c(
                np.asarray(tdata[y]["sigma_c"], dtype=float)[rows_t])
            r      = np.asarray(res.residuals, dtype=float)[soft] / sc[soft]
            n_soft, zsq_r = int(soft.sum()), float(np.sum(r ** 2))
            d = per_ts[y].diagnostics
            rows.append({
                "year":                    y,
                "n_edges":                 int(n_e[y]),
                "zsq_edges":               float(zsq_e[y]),
                "n_soft_rows":             n_soft,
                "zsq_soft_rows":           zsq_r,
                "n_rows_kept":             d.n_rows_kept,
                "n_scale_totals_left_out": d.n_scale_totals_left_out,
                "n_bound_active":          d.n_bound_active,
                "n_bound_active_at_prior": int(n_at[y]),
            })
        b = pd.DataFrame(rows)
        b.loc[len(b)] = {"year": "all", **b.drop(columns="year").sum(skipna=False).to_dict()}
        b["zsq_total"]     = b["zsq_edges"] + b["zsq_soft_rows"]
        b["dof"]           = (b["n_rows_kept"] + b["n_scale_totals_left_out"]
                              + b["n_bound_active"] - b["n_bound_active_at_prior"])
        dof_run = float(b.loc[b["year"] == "all", "dof"].iloc[0])
        if dof_run <= 0.0:                 # NaN (no active-set counts) passes
            raise ValueError(f"the run's degrees of freedom are {dof_run:g}: the Birge "
                             "ratio Σz²/dof is undefined")
        b["birge_ratio"]   = b["zsq_total"] / b["dof"]
        b["z_alpha"]       = self.z_alpha
        b["z_alpha_birge"] = (np.nan if self.ablation
                              else self.z_alpha * np.sqrt(b["birge_ratio"]))
        for col in ("n_edges", "n_soft_rows", "n_rows_kept", "n_scale_totals_left_out",
                    "n_bound_active", "n_bound_active_at_prior", "dof"):
            if b[col].notna().all():
                b[col] = b[col].astype(np.int64)
        self._birge_cache = b[["year", "n_edges", "zsq_edges", "n_soft_rows", "zsq_soft_rows",
                               "zsq_total", "n_rows_kept", "n_scale_totals_left_out",
                               "n_bound_active", "n_bound_active_at_prior", "dof",
                               "birge_ratio", "z_alpha", "z_alpha_birge"]]
        return self._birge_cache

    def birge_ratio(self) -> float:
        """Return the run-level Birge ratio, the ``"all"`` row of :meth:`birge`.

        Returns
        -------
        float
            The ratio ``R``.
        """
        b = self.birge()
        return float(b.loc[b["year"] == "all", "birge_ratio"].iloc[0])

    def birge_interval(self, frame: pd.DataFrame, birge_ratio=None) -> pd.DataFrame:
        """Return the Birge-scaled interval ``a* ± z_α·√R·σ_a*`` per row of ``frame``.

        ``R`` defaults to the run-level :meth:`birge_ratio`. The lower end clips at
        the edge's lower-bound row ``l`` the way Stage 5 clips the stored one
        (``min(max(·, l), a*)``). ``frame``'s ``lower`` / ``upper`` are not touched.
        Raises on an ablation run, whose ``σ_a*`` is not the fitted estimator's.

        Parameters
        ----------
        frame : pandas.DataFrame
            An :meth:`edge_frame`.
        birge_ratio : float, optional
            ``R``; the run-level :meth:`birge_ratio` when ``None``.

        Returns
        -------
        pandas.DataFrame
            The columns ``lower_birge`` and ``upper_birge`` on the index of ``frame``.

        Raises
        ------
        ValueError
            If the run is a scale-total ablation run.
        """
        if self.ablation:
            raise ValueError("no Birge interval on a scale-total ablation run: its σ_a* "
                             "comes from the reduced S(t), its a* from the full fit")
        R    = self.birge_ratio() if birge_ratio is None else float(birge_ratio)
        a    = frame["a_post"].to_numpy(dtype=float)
        half = self.z_alpha * np.sqrt(R) * frame["sigma_a_star"].to_numpy(dtype=float)
        lower, upper = a - half, a + half
        lb  = self._lower_bounds()[frame["edge_id"].to_numpy(dtype=np.int64)]
        has = ~np.isnan(lb)
        lower[has] = np.minimum(np.maximum(lower[has], lb[has]), a[has])
        return pd.DataFrame({"lower_birge": lower, "upper_birge": upper}, index=frame.index)

    def _lower_bounds(self) -> np.ndarray:
        """Each edge's lower-bound row ``l`` (NaN without one), scattered from the
        ``lower_bound`` Stage 5 persisted for each year over its ``cols_t``."""
        out = np.full(int(self._cr.G.shape[1]), np.nan)
        for ts in self._unc.per_timestep.values():
            out[np.asarray(ts.cols_t, dtype=np.int64)] = ts.lower_bound
        return out

    @staticmethod
    def contraction_summary(frame: pd.DataFrame) -> pd.DataFrame:
        """Return the edge count and Σ weight (kt) per year, valuation, prior class, quadrant.

        Parameters
        ----------
        frame : pandas.DataFrame
            An :meth:`edge_frame`.

        Returns
        -------
        pandas.DataFrame
            One row per combination, with ``n_edges`` and ``weight_kt``.
        """
        g = frame.groupby(["year", "valuation", "prior_class", "quadrant"],
                          sort=True, observed=True)
        out = g.agg(n_edges=("edge_id", "size"),
                    weight_kt=("weight", "sum")).reset_index()
        out["n_edges"] = out["n_edges"].astype(np.int64)
        return out

    @staticmethod
    def contraction_by_category(frame: pd.DataFrame) -> pd.DataFrame:
        """Return the posterior contraction per **category**.

        A category is ``from_sector→to_sector valuation``, the sweep's label; the
        contraction runs over the edge-years with a finite ``kappa``.

        Columns: ``valuation``, ``category``, ``n_edge_years``, ``n_pinned`` and
        ``pinned_share`` (bound-active edge-years, whose ``kappa`` is 1 by
        construction), ``weight_kt`` (Σ ``weight``), ``kappa_weighted`` (Σ weight·κ /
        Σ weight over every edge-year of the category) and ``kappa_median`` (the
        median κ over the edge-years *not* pinned; NaN where all are). Sorted by
        valuation, then category. Needs the edge-meta columns, so the frame must
        have been built with an accounting structure.

        Parameters
        ----------
        frame : pandas.DataFrame
            An :meth:`edge_frame`.

        Returns
        -------
        pandas.DataFrame
            One row per category.
        """
        need = ["from_sector", "to_sector", "valuation", "weight", "kappa",
                "bound_active"]
        missing = [c for c in need if c not in frame.columns]
        if missing:
            raise KeyError(f"contraction_by_category needs the column(s) {missing}: "
                           "build the edge frame with an accounting structure")
        f = frame[np.isfinite(frame["kappa"].to_numpy(dtype=float))]
        pinned = f["bound_active"].to_numpy(dtype=bool)
        w, k = f["weight"].to_numpy(dtype=float), f["kappa"].to_numpy(dtype=float)
        cat = (f["from_sector"].astype(str) + "→" + f["to_sector"].astype(str) + " "
               + f["valuation"].astype(str))
        g = pd.DataFrame({"valuation":  f["valuation"].to_numpy(),
                          "category":   cat.to_numpy(),
                          "w":          w,
                          "wk":         w * k,
                          "pinned":     pinned,
                          "k_unpinned": np.where(pinned, np.nan, k)}) \
              .groupby(["valuation", "category"], sort=True)
        out = pd.DataFrame({
            "n_edge_years":   g.size(),
            "n_pinned":       g["pinned"].sum(),
            "weight_kt":      g["w"].sum(),
            "kappa_weighted": g["wk"].sum() / g["w"].sum(),
            "kappa_median":   g["k_unpinned"].median(),
        }).reset_index()
        for col in ("n_edge_years", "n_pinned"):
            out[col] = out[col].astype(np.int64)
        out["pinned_share"] = out["n_pinned"] / out["n_edge_years"]
        return out


def _share(mask: np.ndarray, weight=None) -> float:
    """Share of ``True`` in ``mask``, weighted by ``weight`` when given; NaN when
    there is nothing to share."""
    if weight is None:
        return float(mask.mean()) if mask.size else np.nan
    total = float(np.sum(weight))
    return float(np.sum(weight[mask]) / total) if total > 0.0 else np.nan
