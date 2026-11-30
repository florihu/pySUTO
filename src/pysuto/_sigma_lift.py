"""
_sigma_lift.py
==============
The Stage 3 Lp lift of σ_a and σ_c:
``σ' = (|σ|^p + |cv_min·centre|^p + |abs_floor|^p)^(1/p)`` (:func:`pysuto.lp.lp_combine_axis`).
It sits beside :mod:`pysuto._conditioning`, which holds the solver-side floors and ceiling; the two are different rules and
apply at different stages (this one writes the σ the run stores, that one conditions what the QP reads).

The relative term ``cv_min·|centre|`` is a modelling claim about how tightly σ_a is
believed, so the lifted σ_a flows into the p_mean-mode σ_c (REP 2026-05-13 §7); the
absolute floor is the numerical safety net. Hard rows keep σ_c = 0: the caller passes the
soft-row mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pysuto.logging import get_logger
from pysuto.lp import lp_combine_axis

_log = get_logger(__name__)


@dataclass(frozen=True)
class SigmaLift:
    """One Lp lift: the CV floor ``cv_min``, the absolute floor and the exponent ``p``."""

    cv_min:    float
    abs_floor: float
    p:         float

    @property
    def active(self) -> bool:
        return self.cv_min > 0 or self.abs_floor > 0

    def lift(self, sigma: np.ndarray, centre: np.ndarray) -> tuple[np.ndarray, int, int]:
        """``(σ', n_cv_lifted, n_abs_lifted)``: σ Lp-combined with ``cv_min·|centre|``
        and the absolute floor; the counts are the entries a component lifted by
        ≥ 10 % (diagnostic only)."""
        cv_term  = self.cv_min * np.abs(centre)
        abs_term = self.abs_floor
        sigma_new = lp_combine_axis(
            np.stack(np.broadcast_arrays(sigma, cv_term, abs_term)), self.p, axis=0)
        # "lifted ≥10%": the floor term is at least 10 % of the original σ (for σ = 0,
        # any positive floor counts).
        n_cv  = int((10.0 * cv_term  >= np.abs(sigma)).sum() if self.cv_min    > 0 else 0)
        n_abs = int((10.0 * abs_term >= np.abs(sigma)).sum() if self.abs_floor > 0 else 0)
        return sigma_new, n_cv, n_abs

    def lift_prior(self, sigma_a: np.ndarray, a0: np.ndarray) -> np.ndarray:
        """σ_a lifted around the prior ``a0``; ``sigma_a`` itself when the lift is off."""
        if not self.active:
            return sigma_a
        sigma_a, n_cv, n_abs = self.lift(sigma_a, a0)
        _log.info(
            "σ_a Lp regularization (p=%.2f): %d edges CV-lifted "
            "(CV_min=%.3f), %d edges abs-lifted (abs_floor=%.0e)",
            self.p, n_cv, n_abs, self.cv_min, self.abs_floor,
        )
        return sigma_a

    def lift_rows(self, timestep_data: dict, soft_mask: np.ndarray) -> None:
        """Lift ``td["sigma_c"]`` of every year around ``td["c"]`` on the soft rows, in
        place; a hard row keeps σ_c = 0."""
        if not (soft_mask.any() and self.active):
            return
        n_cv_total, n_abs_total = 0, 0
        for td in timestep_data.values():
            sc, c_arr = td["sigma_c"], td["c"]
            sc_free, n_cv, n_abs = self.lift(sc[soft_mask], c_arr[soft_mask])
            sc[soft_mask] = sc_free
            td["sigma_c"] = sc
            n_cv_total  += n_cv
            n_abs_total += n_abs
        _log.info(
            "σ_c Lp regularization (p=%.2f, %d free rows × %d timesteps): "
            "%d (row, t) entries CV-lifted (CV_min=%.3f), %d abs-lifted "
            "(abs_floor=%.0e)",
            self.p, int(soft_mask.sum()), len(timestep_data),
            n_cv_total, self.cv_min, n_abs_total, self.abs_floor,
        )
