"""unc.py
======
Pedigree-based uncertainty of a feed (``PedigreeScores``: Laner et al. 2016, Eq. 1-3),
the container of its result (``PropagationResult``) and the CV-invariant power-mean
propagation through a sparse weight matrix (``UncertaintyMixin``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict

import numpy as np

from pysuto.lp import P_DEFAULT


# =============================================================================
# PEDIGREE SCORES  (Laner et al. 2016, Table 1)
# =============================================================================

VALID_SCORES = frozenset({1, 2, 3, 4})

SENSITIVITY_PARAMS: Dict[str, float] = {
    # a-parameter for each sensitivity level (b is universal = 1.105)
    "not_sensitive":    0.375,
    "medium_sensitive": 0.750,
    "highly_sensitive": 1.500,
}

B_UNIVERSAL = 1.105          # shared exponential base parameter


@dataclass
class PedigreeScores:
    """
    Hold the five data-quality indicator scores (1–4) and the sensitivity levels.

    Each indicator except reliability has a sensitivity level.

    Parameters
    ----------
    reliability : int
        Score for data reliability (1 = best, 4 = worst).
        Uses its own exponential function with a non-zero CV at score 1.
    completeness : int
        Score for completeness.
    temporal_correlation : int
        Score for temporal correlation.
    geographical_correlation : int
        Score for geographical correlation.
    other_correlation : int
        Score for other correlation.
    completeness_sensitivity : str
        Sensitivity level of completeness: one of "not_sensitive",
        "medium_sensitive" and "highly_sensitive".
    temporal_sensitivity : str
        Sensitivity level of temporal correlation, from the same set.
    geographical_sensitivity : str
        Sensitivity level of geographical correlation, from the same set.
    other_sensitivity : str
        Sensitivity level of other correlation, from the same set.
    """
    reliability:               int = 1
    completeness:              int = 1
    temporal_correlation:      int = 1
    geographical_correlation:  int = 1
    other_correlation:         int = 1

    completeness_sensitivity:     str = "medium_sensitive"
    temporal_sensitivity:         str = "medium_sensitive"
    geographical_sensitivity:     str = "medium_sensitive"
    other_sensitivity:            str = "medium_sensitive"

    def __post_init__(self):
        for attr in ("reliability", "completeness", "temporal_correlation",
                     "geographical_correlation", "other_correlation"):
            v = getattr(self, attr)
            if v not in VALID_SCORES:
                raise ValueError(
                    f"Score '{attr}' must be in {{1,2,3,4}}, got {v}."
                )
        for attr in ("completeness_sensitivity", "temporal_sensitivity",
                     "geographical_sensitivity", "other_sensitivity"):
            v = getattr(self, attr)
            if v not in SENSITIVITY_PARAMS:
                raise ValueError(
                    f"Sensitivity '{attr}' must be one of "
                    f"{set(SENSITIVITY_PARAMS)}, got '{v}'."
                )

    # ------------------------------------------------------------------
    # Individual CVs  (Laner et al. 2016, Equations 1 & 2, Table 2)
    # ------------------------------------------------------------------

    @staticmethod
    def _cv_reliability(score: int) -> float:
        """
        Equation (2) from Laner et al.:
            CV = a * exp(b * score)
        with a=0.75, b=1.105.
        Produces a non-zero CV even at score=1 (best data always has
        some generation imperfection).
        """
        a = 0.750
        return a * np.exp(B_UNIVERSAL * score) / 100.0   # return as fraction

    @staticmethod
    def _cv_other(score: int, sensitivity: str) -> float:
        """
        Equation (1) from Laner et al.:
            CV = 0           if score == 1
            CV = a * exp(b*(score-1))   otherwise
        Returns CV as a fraction (not percent).
        """
        if score == 1:
            return 0.0
        a = SENSITIVITY_PARAMS[sensitivity]
        return a * np.exp(B_UNIVERSAL * (score - 1)) / 100.0

    # ------------------------------------------------------------------
    # Aggregated total CV  (Equation 3)
    # ------------------------------------------------------------------

    def total_cv(self) -> float:
        r"""
        Aggregate individual CVs via sum-in-quadrature:

            CV_tot = sqrt(CV_rel^2 + CV_comp^2 + CV_temp^2
                          + CV_geo^2  + CV_other^2)

        Returns
        -------
        float
            Total coefficient of variation as a *fraction* (e.g. 0.15
            means ±15 % at 1 σ).
        """
        cv_rel  = self._cv_reliability(self.reliability)
        cv_comp = self._cv_other(self.completeness,
                                 self.completeness_sensitivity)
        cv_temp = self._cv_other(self.temporal_correlation,
                                 self.temporal_sensitivity)
        cv_geo  = self._cv_other(self.geographical_correlation,
                                 self.geographical_sensitivity)
        cv_oth  = self._cv_other(self.other_correlation,
                                 self.other_sensitivity)

        return float(
            np.sqrt(cv_rel**2 + cv_comp**2 + cv_temp**2
                    + cv_geo**2 + cv_oth**2)
        )

    def summary(self) -> dict:
        """
        Return all individual CVs and the total.

        Returns
        -------
        dict
            Coefficients of variation as fractions, keyed ``cv_reliability``,
            ``cv_completeness``, ``cv_temporal_correlation``,
            ``cv_geographical_correlation``, ``cv_other_correlation`` and
            ``cv_total``.
        """
        return {
            "cv_reliability":              self._cv_reliability(self.reliability),
            "cv_completeness":             self._cv_other(self.completeness,
                                               self.completeness_sensitivity),
            "cv_temporal_correlation":     self._cv_other(self.temporal_correlation,
                                               self.temporal_sensitivity),
            "cv_geographical_correlation": self._cv_other(self.geographical_correlation,
                                               self.geographical_sensitivity),
            "cv_other_correlation":        self._cv_other(self.other_correlation,
                                               self.other_sensitivity),
            "cv_total":                    self.total_cv(),
        }


# =============================================================================
# PROPAGATION RESULT
# =============================================================================

@dataclass
class PropagationResult:
    """
    Container returned by ``UncertaintyMixin.apply_with_uncertainty``.

    Parameters
    ----------
    F_root : np.ndarray, shape (N_root,)
        Point-estimate root-edge flow vector  W^T @ F_src.
    sigma_root : np.ndarray, shape (N_root,)
        Per-edge standard deviation after error propagation.
    cv_root : np.ndarray, shape (N_root,)
        Per-edge coefficient of variation (sigma / F_root).
        NaN where F_root == 0.
    cv_src : float
        The dataset-level total CV used as input.
    row_penalized : np.ndarray, shape (N_root,), optional
        Boolean provenance mask of the edges whose σ a per-edge ``cv_root_scale``
        inflated (for example the ROW pedigree penalty). ``None`` when no penalty
        applied. The caller sets it; propagation does not.
    observed_zero : np.ndarray, shape (N_root,), optional
        Boolean mask of the edges that the feed reports at exactly 0 with σ > 0;
        they count as covered at 0, never as a gap. ``None`` when the feed has
        none. The caller sets it; propagation does not.
    """
    F_root:    np.ndarray
    sigma_root: np.ndarray
    cv_root:   np.ndarray
    cv_src:    float
    row_penalized: Optional[np.ndarray] = None
    observed_zero: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        return (
            f"PropagationResult("
            f"F_root.shape={self.F_root.shape}, "
            f"cv_src={self.cv_src:.4f}, "
            f"mean_cv_root={np.nanmean(self.cv_root):.4f})"
        )


# =============================================================================
# EXTENSION MIXIN  –  add to DataFeed (or use directly on WeightMatrix)
# =============================================================================

class UncertaintyMixin:
    """
    Mixin that adds pedigree-based uncertainty and error propagation to a feed object.

    The host object owns ``weight_matrix`` (scipy.sparse CSR, N_src × N_root),
    ``F_src`` (np.ndarray, shape (N_src,), optional default) and ``pedigree``
    (``PedigreeScores``). ``DataFeed`` mixes it in; it also works standalone.
    """

    # ------------------------------------------------------------------
    # Attach pedigree
    # ------------------------------------------------------------------

    def set_pedigree(self, pedigree: PedigreeScores) -> None:
        """
        Attach a ``PedigreeScores`` object to this feed.

        Parameters
        ----------
        pedigree : PedigreeScores
            Pedigree scores of the feed; ``apply_with_uncertainty`` reads them.
        """
        self.pedigree: PedigreeScores = pedigree

    # ------------------------------------------------------------------
    # Core propagation
    # ------------------------------------------------------------------

    def apply_with_uncertainty(
        self,
        F_src: Optional[np.ndarray] = None,
        pedigree: Optional[PedigreeScores] = None,
        p: float = P_DEFAULT,
        cv_root_scale: Optional[np.ndarray] = None,
    ) -> PropagationResult:
        r"""
        Map F_src through the weight matrix and propagate uncertainty.

        The point estimate is ``F_root = W^T @ F_src``. For every root edge j the
        normalized fan-in shares are ``ω_ij = |W_ij · f_i| / Σ_k |W_kj · f_k|``,
        so ``Σ_i ω_ij = 1``. The CV-invariant power-mean then gives
        ``CV_root[j] = CV_tot · (Σ_i ω_ij^p)^(1/p)`` and
        ``σ_root[j] = CV_root[j] · |F_root[j]|``.

        ``CV_root[j] <= CV_tot`` holds for every j when p >= 1. σ_root scales
        linearly with ``|F_root[j]|``, so a sign cancellation in F_root does not
        inflate the absolute σ. With p = 2 this is the inverse-variance form. The
        pySUTO range is p in [1.1, 1.5].

        Parameters
        ----------
        F_src : array-like, shape (N_src,), optional
            Source flow vector. Falls back to self.F_src if not given.
        pedigree : PedigreeScores, optional
            Override the instance-level pedigree for this call.
        p : float, default ``P_DEFAULT``
            Power-mean exponent. p >= 1 is required for the diversification
            invariant to hold.
        cv_root_scale : numpy.ndarray, shape (N_root,), optional
            Per-root-edge multiplier of the CV (for example the ROW penalty).

        Returns
        -------
        PropagationResult
            Root flows, σ, per-edge CV and the dataset-level CV.

        Raises
        ------
        ValueError
            If p < 1, or no ``F_src`` or no pedigree is available.
        """
        # --- resolve inputs -------------------------------------------
        if not p >= 1.0:
            raise ValueError(
                f"Lp exponent p must be >= 1 (the diversification invariant needs "
                f"it; the pySUTO range is [1.1, 1.5]), got {p!r}."
            )
        if F_src is None:
            if not hasattr(self, "F_src") or self.F_src is None:
                raise ValueError(
                    "No F_src supplied and none stored on the instance."
                )
            F_src = self.F_src
        F_src = np.asarray(F_src, dtype=float)

        pg = pedigree if pedigree is not None else getattr(self, "pedigree", None)
        if pg is None:
            raise ValueError(
                "No PedigreeScores attached.  Call set_pedigree() first "
                "or pass pedigree= directly."
            )

        cv_tot = pg.total_cv()

        # --- point estimate -------------------------------------------
        #   W is (N_src × N_root); W^T @ F_src → shape (N_root,)
        W = self.weight_matrix   # scipy.sparse CSR (N_src × N_root)
        F_root = np.asarray(W.T @ F_src).ravel()

        # --- CV-invariant σ propagation ------------------------------
        # A_ij = |W_ij · f_i|  (entry-wise absolute-value contributions)
        # S[j] = Σ_i A_ij      (column sum: total absolute fan-in at j)
        # ω_ij = A_ij / S[j]   (normalized shares; column j sums to 1)
        # CV_root[j] = CV_tot · ( Σ_i ω_ij^p )^(1/p)
        # σ_root[j]  = CV_root[j] · |F_root[j]|
        A = W.copy()
        row_idx = A.tocoo(copy=False).row
        A.data = np.abs(A.data * F_src[row_idx])
        S = np.asarray(A.sum(axis=0)).ravel()       # length N_root
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_S = np.where(S > 0.0, 1.0 / S, 0.0)
        # ω_ij = A_ij / S[j]; multiply each column by inv_S[col]
        Omega = A.copy()
        col_idx = Omega.tocoo(copy=False).col
        Omega.data = Omega.data * inv_S[col_idx]
        # Σ ω_ij^p along axis=0
        Omega_p = Omega.copy()
        Omega_p.data = Omega_p.data ** p
        sum_omega_p = np.asarray(Omega_p.sum(axis=0)).ravel()

        cv_root_arr = cv_tot * np.power(np.maximum(sum_omega_p, 0.0), 1.0 / p)
        cv_root_arr = np.where(np.asarray(sum_omega_p) > 0.0, cv_root_arr, 0.0)
        # Optional per-root-edge CV multiplier (ROW penalty supplies this; the
        # mixin stays agnostic about why an edge is scaled).
        if cv_root_scale is not None:
            cv_root_arr = cv_root_arr * np.asarray(cv_root_scale, dtype=float)
        sigma_root = cv_root_arr * np.abs(F_root)

        # --- reported per-edge CV (sigma / |F|; NaN where F=0) -------
        with np.errstate(invalid="ignore", divide="ignore"):
            cv_root = np.where(F_root != 0.0, sigma_root / np.abs(F_root), np.nan)

        return PropagationResult(
            F_root=F_root,
            sigma_root=sigma_root,
            cv_root=cv_root,
            cv_src=cv_tot,
        )

    # ------------------------------------------------------------------
    # Convenience: store F_src on instance
    # ------------------------------------------------------------------

    def set_F_src(self, F_src: np.ndarray) -> None:
        """
        Store a source-flow vector on the instance for repeated use.

        Parameters
        ----------
        F_src : numpy.ndarray, shape (N_src,)
            Source flows; ``apply_with_uncertainty`` falls back to them.
        """
        self.F_src = np.asarray(F_src, dtype=float)