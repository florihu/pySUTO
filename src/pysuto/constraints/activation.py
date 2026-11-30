"""
activation.py
=============
The rows of one year: which rows of a :class:`~pysuto.constraints.base.ConstraintBlock`
are active in year ``t`` and which ``c`` / ``σ_c`` they carry. ``G`` and the row identity
never change with the year; :func:`rows_at` is the one rule that does.

Public API
----------
SIGMA_C_INACTIVE, BOUND_C_INACTIVE         The values of a switched-off row
rows_at(block, t, f_agg, sigma_agg)        ``(c_t, σ_c_t)`` of every row of ``block``
RatioSigma                                 σ_r → flow space of soft ratio rows (prior rule)
SumPrior                                   ``fraction_of_flow`` / ``p_mean`` sum rows (prior rule)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from pysuto.lp import lp_combine_axis
from pysuto.relation.relation import Relation

# σ_c of a soft row switched off in a year other than its own. Squared in the objective
# (1/σ_c)² = 1e-20, four orders below any realistic floor, so the row's slack ε is
# essentially unpenalised and the row is inactive.
SIGMA_C_INACTIVE: float = 1e10

# RHS of a hard ``le`` row switched off: ``A x ≤ BOUND_C_INACTIVE`` is a no-op, with
# u_max = 1e9 and typical ratios |r| ≤ 4000 the worst case |A x| ≤ 4e12 ≪ 1e15.
BOUND_C_INACTIVE: float = 1e15


def rows_at(block, t, f_agg: np.ndarray, sigma_agg: np.ndarray):
    """``(c_t, σ_c_t)`` of every row of ``block`` in year ``t``.

    The prior rules of ``block.rules`` set the ``c`` / ``σ_c`` of their rows from the
    prior ``f_agg`` / ``σ_agg``; the other rows keep ``block.c`` / ``block.sigma_c``.
    Then every gated row whose ``row_meta["time"]`` is another year is switched off the
    one way its hardness allows: a soft row gets ``c = 0`` and
    ``σ_c = SIGMA_C_INACTIVE``, a hard ``le`` row ``c = BOUND_C_INACTIVE``. A row
    without a ``time`` is active in every year (the per-year partition rejects it, #51).
    """
    c_t       = block.c.copy()
    sigma_c_t = block.sigma_c.copy()
    for rule in block.rules:
        rule.apply(c_t, sigma_c_t, f_agg, sigma_agg)
    if block.gated is not None and block.gated.any():
        times = block.row_meta["time"]
        off   = (block.gated & times.notna().to_numpy()
                 & (times.astype(str).to_numpy() != str(t)))
        hard  = block.row_meta["is_hard"].to_numpy(dtype=bool)
        c_t[off & ~hard]       = 0.0
        sigma_c_t[off & ~hard] = SIGMA_C_INACTIVE
        c_t[off & hard]        = BOUND_C_INACTIVE
    return c_t, sigma_c_t


@dataclass(frozen=True, eq=False)
class RatioSigma:
    """σ_c of soft ratio rows in flow space against the prior: the relative σ_r of each
    row (floored) times the scale of its numerator and denominator.

    Symmetric ratios (r ≠ 0) scale by ``max(Σ|a₀,num|, |r|·Σ|a₀,denom|)``; net-stock
    bands (``scale_mode="denominator"``, r = 0) by the throughput ``Σ|a₀,denom|`` alone,
    else ``|r|·den = 0`` would collapse σ_c to the absolute floor (quasi-hard). The
    absolute floor keeps σ_c finite when the throughput collapses.

    ``rows`` are the block rows the rule writes; the ``*_idx`` arrays index the rule's own
    ratio rows ``0 … len(rows) − 1``.
    """
    rows:             np.ndarray
    num_row:          np.ndarray
    num_edge:         np.ndarray
    den_row:          np.ndarray
    den_edge:         np.ndarray
    abs_r:            np.ndarray
    denominator_only: np.ndarray
    sigma_r:          np.ndarray
    sigma_rel_floor:  float
    scale_abs_floor:  float

    @classmethod
    def from_relations(cls, relations: list[Relation], sigma_rel_floor: float,
                       scale_abs_floor: float) -> "RatioSigma":
        """The rule of ``relations`` (ratio relations, numerator edges first), which
        become the block's rows ``0 … len(relations) − 1``."""
        rn, cn, rd, cd, rabs, den_mode = [], [], [], [], [], []
        for row_id, rel in enumerate(relations):
            num_cols = rel.edges[:rel.n_num]
            den_cols = rel.edges[rel.n_num:]
            rn += [row_id] * len(num_cols); cn += list(num_cols)
            rd += [row_id] * len(den_cols); cd += list(den_cols)
            rabs.append(abs(rel.coefficients[rel.n_num]))
            den_mode.append(rel.scale_mode == "denominator")
        return cls(
            rows             = np.arange(len(relations), dtype=np.int64),
            num_row          = np.asarray(rn, dtype=np.int64),
            num_edge         = np.asarray(cn, dtype=np.int64),
            den_row          = np.asarray(rd, dtype=np.int64),
            den_edge         = np.asarray(cd, dtype=np.int64),
            abs_r            = np.asarray(rabs),
            denominator_only = np.asarray(den_mode, dtype=bool),
            sigma_r          = np.array([rel.sigma for rel in relations],
                                        dtype=np.float64),
            sigma_rel_floor  = float(sigma_rel_floor),
            scale_abs_floor  = float(scale_abs_floor),
        )

    def shifted(self, offset: int) -> "RatioSigma":
        return replace(self, rows=self.rows + offset)

    def apply(self, c_t, sigma_c_t, f_agg, sigma_agg) -> None:
        n         = len(self.rows)
        num_scale = np.zeros(n)
        den_scale = np.zeros(n)
        np.add.at(num_scale, self.num_row, np.abs(f_agg[self.num_edge]))
        np.add.at(den_scale, self.den_row, np.abs(f_agg[self.den_edge]))
        scale = np.where(self.denominator_only, den_scale,
                         np.maximum(num_scale, self.abs_r * den_scale))
        scale = np.maximum(scale, self.scale_abs_floor)
        sigma_c_t[self.rows] = np.maximum(self.sigma_r, self.sigma_rel_floor) * scale


@dataclass(frozen=True, eq=False)
class SumPrior:
    """``c`` / ``σ_c`` of sum rows whose σ rule reads the prior (tests-only factories of
    :class:`~pysuto.constraints.sum.SumConstraintBuilder`).

    ``fraction_of_flow``: ``σ_c = fraction · Σ|f_agg|`` over the row's ``edges``.
    ``p_mean``: ``c = Σ f_agg`` over ``edges`` and ``σ_c`` the Lp combination (exponent
    ``p``) of ``σ_agg`` over ``edges``, a NaN reading as 0.
    """
    rows:      np.ndarray
    modes:     tuple
    fractions: tuple
    edges:     tuple
    p:         float

    def shifted(self, offset: int) -> "SumPrior":
        return replace(self, rows=self.rows + offset)

    def apply(self, c_t, sigma_c_t, f_agg, sigma_agg) -> None:
        for row, mode, fraction, ids in zip(self.rows, self.modes, self.fractions,
                                            self.edges):
            if mode == "fraction_of_flow":
                total = float(np.nansum(np.abs(f_agg[ids]))) if len(ids) else 0.0
                sigma_c_t[row] = fraction * total
            elif len(ids):                      # p_mean
                c_t[row]       = float(np.nansum(f_agg[ids]))
                sigma_c_t[row] = float(lp_combine_axis(
                    np.where(np.isnan(sigma_agg[ids]), 0.0, sigma_agg[ids]), self.p))
