"""
agg.py
======
AggregationResult  –  dataclass holding the output of Stage 2 collection
                       and aggregation (and later imputation).

AggregationMath    –  inverse-variance weighted aggregation of N_f feeds
                       onto the N_r root-edge axis.

Mathematical summary (see docs/architecture.md § Stage 2 — Aggregation & Imputation)
--------------------------------------------
    P[k, j]     = 1 / sigma[k, j]²        (precision; 0 where not covered)
    Omega[k, j] = P[k, j] / sum_k P[k, j] (normalised weight; 0 where not covered)
    f_agg[j]    = sum_k  Omega[k, j] * F[k, j]                     (BLUE estimator)
    sigma_agg[j]= ( sum_k |Omega[k, j] · sigma[k, j]|^p )^(1/p)    (Lp / power-mean)

Invariants
----------
  • Every covered column of Omega sums to 1.
  • sigma_agg[j] ≤ max_k sigma[k, j] for every p ∈ (1, 2]; a single covering feed
    passes through unchanged.  sigma_agg[j] ≤ min_k sigma[k, j] holds exactly at
    p = 2 only: at p = 1.3, σ = (1, 100) gives σ_agg = 1.0018 > min σ.
  • Uncovered edges (no feed contributes): f_agg = NaN, sigma_agg = NaN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List

import numpy as np

from pysuto.logging import get_logger
from pysuto.lp import P_DEFAULT, lp_combine_axis

logger = get_logger("agg")


# =============================================================================
# AggregationResult
# =============================================================================

@dataclass
class AggregationResult:
    """Output of ``FeedCollector.aggregate``, updated in place by ``ImputationEngine``.

    Parameters
    ----------
    f_agg : numpy.ndarray
        Shape ``[N_r]``. Inverse-variance weighted mean; NaN = not covered.
    sigma_agg : numpy.ndarray
        Shape ``[N_r]``. Combined uncertainty; NaN = not covered.
    Omega : numpy.ndarray
        Shape ``[N_f × N_r]``. Provenance weights; 0 where a feed does not cover.
    F : numpy.ndarray
        Shape ``[N_f × N_r]``. Raw observations; NaN where a feed does not cover.
    Sigma : numpy.ndarray
        Shape ``[N_f × N_r]``. Per-feed standard deviations; NaN where not covered.
    feed_ids : list of str
        Feed IDs, the row labels of ``F`` and ``Sigma``.
    coverage : numpy.ndarray
        Shape ``[N_r]``, bool. True where at least one feed has a valid observation.
    imputation_log : object or None, default None
        Attached by ``ImputationEngine`` after imputation; ``None`` until then.
    imputation_metadata : object or None, default None
        Run metadata attached by ``ImputationEngine`` with the log.
    flat_prior : numpy.ndarray or None, default None
        Shape ``[N_r]``, bool. True where the last-resort ``FlatPriorImputer`` filled
        the edge; ``None`` on a run from before it was recorded.
    _imp_run_id : str or None, default None
        Set by the registry, not by the caller; the upstream imputation run.
    """

    f_agg:    np.ndarray
    sigma_agg:np.ndarray
    Omega:    np.ndarray
    F:        np.ndarray
    Sigma:    np.ndarray
    feed_ids: List[str]
    coverage: np.ndarray
    imputation_log:      Optional[object] = field(default=None)
    imputation_metadata: Optional[object] = field(default=None)
    flat_prior:          Optional[np.ndarray] = field(default=None)
    # Provenance: set by ImputationRunRegistry.register() so downstream stages
    # (ConstraintEngine) can record the upstream imputation run.
    _imp_run_id:         Optional[str]    = field(default=None)

    @property
    def n_edges(self) -> int:
        """Number of root edges, ``N_r``."""
        return self.f_agg.shape[0]

    @property
    def n_covered(self) -> int:
        """Number of root edges that at least one feed covers."""
        return int(self.coverage.sum())


# =============================================================================
# AggregationMath
# =============================================================================

class AggregationMath:
    """Aggregate feeds by inverse variance, vectorised.

    All operations run over the full [N_f × N_r] matrices without loops.
    """

    @staticmethod
    def run(
        F:        np.ndarray,
        Sigma:    np.ndarray,
        feed_ids: List[str],
        p:        float = P_DEFAULT,
    ) -> AggregationResult:
        """Aggregate the feeds by inverse variance with Lp σ propagation.

        Parameters
        ----------
        F : numpy.ndarray
            Shape ``[N_f × N_r]``. Observations; NaN where a feed does not cover
            the edge.
        Sigma : numpy.ndarray
            Shape ``[N_f × N_r]``. Standard deviations; NaN where a feed does not
            cover the edge.
        feed_ids : list of str
            Length ``N_f``, the feed IDs.
        p : float, default ``P_DEFAULT``
            Power-mean exponent for ``σ_agg``. p=2 recovers Gaussian quadrature ``σ_agg
            = 1/sqrt(Σ 1/σ_k²)``.

        Returns
        -------
        AggregationResult
            The aggregate prior, its σ, the weights and the coverage mask.

        Raises
        ------
        ValueError
            If a feed has a finite sigma > 0 where ``F`` is NaN (the cell would
            enter the mean as 0), or a negative sigma.
        """
        N_f, N_r = F.shape
        with np.errstate(invalid="ignore"):
            nan_obs = np.isnan(F) & np.isfinite(Sigma) & (Sigma > 0)
            neg_sig = Sigma < 0
        if nan_obs.any() or neg_sig.any():
            raise ValueError(
                f"inconsistent feed cells: {int(nan_obs.sum())} with a NaN observation "
                f"under a finite sigma > 0, {int(neg_sig.sum())} with a negative sigma"
            )
        logger.info("aggregating %d feed(s) over %d root edges (p=%.2f)", N_f, N_r, p)
        for k, fid in enumerate(feed_ids):
            n_cov = int(np.isfinite(Sigma[k]).sum())
            logger.debug("  feed '%s': %d / %d edges covered", fid, n_cov, N_r)

        # Precision: 1/sigma²; uncovered entries (NaN sigma) → 0 precision
        with np.errstate(divide="ignore", invalid="ignore"):
            P = np.where(np.isfinite(Sigma) & (Sigma > 0), 1.0 / Sigma**2, 0.0)

        P_sum = P.sum(axis=0)          # [N_r]
        coverage = P_sum > 0           # [N_r] bool

        # Normalised weight matrix Omega; 0 where not covered
        with np.errstate(divide="ignore", invalid="ignore"):
            Omega = np.where(coverage, P / P_sum[np.newaxis, :], 0.0)

        # f_agg = 1ᵀ(Omega ⊙ F):  replace NaN in F with 0 before dot product
        # Safe because Omega[k,j]=0 everywhere F[k,j]=NaN (enforced above).
        F_filled = np.where(np.isnan(F), 0.0, F)
        f_agg    = np.sum(Omega * F_filled, axis=0)
        f_agg    = np.where(coverage, f_agg, np.nan)

        # σ_agg[j] = ( Σ_k |Ω_kj · σ_k[j]|^p )^(1/p); NaN where uncovered.
        # Mask out feed/edge pairs that are not covered (NaN σ → contribute 0).
        Sigma_safe = np.where(np.isfinite(Sigma), Sigma, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            sigma_agg = np.where(
                coverage,
                lp_combine_axis(Omega * Sigma_safe, p, axis=0),   # [N_r]
                np.nan,
            )

        n_covered = int(coverage.sum())
        logger.info(
            "aggregation done: %d covered, %d missing out of %d edges",
            n_covered, N_r - n_covered, N_r,
        )

        return AggregationResult(
            f_agg     = f_agg,
            sigma_agg = sigma_agg,
            Omega     = Omega,
            F         = F,
            Sigma     = Sigma,
            feed_ids  = list(feed_ids),
            coverage  = coverage,
        )
