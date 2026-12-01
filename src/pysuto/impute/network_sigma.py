"""
network_sigma.py
================
The σ rules of the process-recipe imputer (ADR 0004, 0028): what each fill is worth and
how uncertain it is, with no graph, ledger, scope or bound in sight.

:class:`~pysuto.impute.network.NetworkImputer` walks the supply-use graph, decides which
fill is due and writes it; this module reads ``f`` and ``sigma`` and returns the value and
σ of that fill. Every rule is a stated closed form, not a derivation (ADR 0028): the
regularised inversion of a coefficient (:func:`~pysuto.impute.base._reg_sensitivity`),
the Lp combination of the source σ (:func:`~pysuto.lp.lp_combine`) and the efficiency
and concentration terms in the flow units of the fill. A rule that changes σ is judged by
a measurement, so a change here is never a refactor.

Public API
----------
SourceKind     Which branch fixed a recipe's input total
RecipeLegs     One recipe's edge ids and efficiency as the rules read them
SourceTotal    The recipe's pooled input total S, its σ and the leg status behind it
NetworkSigma   The σ knobs ``p``, ``q``, ``alpha_min`` and the rules that use them
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from pysuto.lp import lp_combine

from .base import _reg_sensitivity

_EPS = 1e-12  # guard for divisions by (1−eff) when eff≈1


class SourceKind(Enum):
    """The branch of :meth:`NetworkSigma.source_total` that fixed ``S``."""
    INPUTS  = "inputs"    # the known inputs, secondaries and imports pooled
    PRODUCT = "product"   # S = Σ products / eff
    WASTE   = "waste"     # S = waste / (1 − eff)


@dataclass(frozen=True)
class RecipeLegs:
    """One recipe as the σ rules read it: edge ids by role, and its efficiency.

    ``primary`` are the same-region Flow / SB-Nature inputs (a missing one blocks the
    forward gate), ``secondary`` the SB-SEM inputs (Scrap: 0 when missing),
    ``imports`` the cross-region Flow→Process inputs (pooled when known, 0 when
    missing; ADR 0010). ``eff_sig`` is the σ of ``eff`` in ratio units and ``eps`` the
    row's relative model-error term.
    """
    primary:   tuple[int, ...]
    secondary: tuple[int, ...]
    imports:   tuple[int, ...]
    products:  tuple[int, ...]
    wastes:    tuple[int, ...]
    eff:       float
    eff_sig:   float
    eps:       float


@dataclass(frozen=True)
class SourceTotal:
    """The recipe's pooled input total ``S`` and the leg status it was read from.

    ``source`` is the :class:`SourceKind` that fixed ``S``. ``eff_term`` is
    ``eff_sig·|S|`` on the ``INPUTS`` branch and 0 elsewhere, where ``sigma`` already
    carries it. The rest is the status of the legs at the moment ``S`` was read, which
    the fills reuse.
    """
    value:             float
    source:            SourceKind
    sigma:             float
    eff_term:          float
    known_primary:     list[int]
    missing_primary:   list[int]
    missing_products:  list[int]
    secondary_sum:     float
    secondary_sigma:   list[float]
    import_sum:        float
    import_sigma:      list[float]

    @property
    def from_inputs(self) -> bool:
        """``S`` is the sum of the known inputs, so the fills are forward fills."""
        return self.source is SourceKind.INPUTS

    def backward_origin(self, legs: RecipeLegs) -> list[int]:
        """The output legs ``S`` was recovered from: the products, or the lone waste."""
        if self.source is SourceKind.PRODUCT:
            return list(legs.products)
        return list(legs.wastes)

    def backward_coefficient(self, eff: float) -> float:
        """The weight of :meth:`backward_origin` in the input: ``1/eff`` or 1."""
        return 1.0 / eff if self.source is SourceKind.PRODUCT else 1.0


@dataclass(frozen=True)
class NetworkSigma:
    """The σ rules of one :class:`~pysuto.impute.network.NetworkImputer`.

    ``p`` is the Lp exponent of every combination; ``q`` and ``alpha_min`` shape the
    bounded sensitivity of an inverted coefficient (:func:`~pysuto.impute.base
    ._reg_sensitivity`). Each rule reads the current ``f`` and ``sigma`` and returns
    numbers; none writes.
    """
    p:         float
    q:         float
    alpha_min: float

    # -- recipe -------------------------------------------------------------

    def source_total(self, f: np.ndarray, sigma: np.ndarray, legs: RecipeLegs, *,
                     relax: bool = False) -> SourceTotal | None:
        """Fix the recipe's pooled input total ``S`` and σ; ``None`` while the gate shuts.

        The first branch that applies wins:

        1. **inputs** — every same-region primary is known, or ``relax`` and at least
           one is (ADR 0010 amendment: a missing parallel route counts 0); ``S`` is the
           known primaries plus the known secondaries and imports.
        2. **inputs, 100 %-secondary** — ``relax``, no primary known, a positive
           secondary: a scrap-fed process has no primary route by construction (Round
           P.1); ``S`` is the secondaries and imports.
        3. **product** — every product known: ``S = Σ products / eff``.
        4. **waste** — a lone waste leg known: ``S = waste / (1 − eff)``.

        A missing secondary or import counts 0 and never blocks the gate (ADR 0010).
        With several products the sum and its Lp σ stand in for the lone product, so the
        single-product branch stays exact (#130).
        """
        p = self.p
        PS, W = list(legs.products), list(legs.wastes)
        P = PS[0] if len(PS) == 1 else None    # the lone product; None for 0 or 2+
        PR, SE, BI = list(legs.primary), list(legs.secondary), list(legs.imports)
        eff, eff_sig = legs.eff, legs.eff_sig

        miss_PR = [i for i in PR if np.isnan(f[i])]
        miss_P = [i for i in PS if np.isnan(f[i])]
        sec_sum = float(sum(f[i] for i in SE if not np.isnan(f[i])))
        sec_sig = [sigma[i] for i in SE if not np.isnan(f[i])]
        imp_sum = float(sum(f[i] for i in BI if not np.isnan(f[i])))
        imp_sig = [sigma[i] for i in BI if not np.isnan(f[i])]
        known_PR = [i for i in PR if not np.isnan(f[i])]

        S     = None
        src   = None
        sig_S = 0.0
        if PR and (not miss_PR or (relax and known_PR)):
            S     = float(sum(f[i] for i in known_PR)) + sec_sum + imp_sum
            src   = SourceKind.INPUTS
            sig_S = lp_combine([sigma[i] for i in known_PR] + sec_sig + imp_sig, p)
        elif relax and not known_PR and sec_sum > 0.0:
            # 100 %-SECONDARY process (ADR 0010 amendment, Round P.1). The rule above
            # keeps the gate closed with no known primary so that a pure data gap never
            # fabricates output. But a process that is entirely scrap-fed has no primary
            # *by construction*, and its input is not missing: it is measured, on the
            # SEM leg. At convergence no known primary plus a known secondary means the
            # region has no primary route, not that its inputs are unknown. Relaxed
            # phase only, so anything derivable the ordinary way already is; the
            # caller's relaxed close then bars filling the absent primary by
            # subtraction, keeping that route an honest NaN gap.
            S     = sec_sum + imp_sum
            src   = SourceKind.INPUTS
            sig_S = lp_combine(sec_sig + imp_sig, p)
        elif PS and not miss_P and eff > _EPS:
            # Σ products = eff·S: with several products the sum and its lp_combine σ
            # stand in for the lone product's value and σ (single branch exact, #130)
            f_PS = f[P] if P is not None else float(sum(f[i] for i in PS))
            sig_PS = sigma[P] if P is not None else lp_combine([sigma[i] for i in PS], p)
            S     = float(f_PS / eff)
            src   = SourceKind.PRODUCT
            sig_S = lp_combine(
                [_reg_sensitivity(1.0 / eff, self.q, self.alpha_min) * sig_PS,
                 abs(S) / eff * eff_sig], p,
            )
        elif len(W) == 1 and not np.isnan(f[W[0]]) and (1.0 - eff) > _EPS:
            S     = float(f[W[0]] / (1.0 - eff))
            src   = SourceKind.WASTE
            sig_S = lp_combine(
                [_reg_sensitivity(1.0 / (1.0 - eff), self.q, self.alpha_min)
                 * sigma[W[0]],
                 abs(S) / (1.0 - eff) * eff_sig], p,
            )
        if S is None:
            return None
        return SourceTotal(
            value=S, source=src, sigma=sig_S,
            eff_term=eff_sig * abs(S) if src is SourceKind.INPUTS else 0.0,
            known_primary=known_PR, missing_primary=miss_PR, missing_products=miss_P,
            secondary_sum=sec_sum, secondary_sigma=sec_sig,
            import_sum=imp_sum, import_sigma=imp_sig,
        )

    def product(self, f: np.ndarray, sigma: np.ndarray, legs: RecipeLegs,
                total: SourceTotal) -> tuple[float, float]:
        """Value and σ of the lone missing product: ``eff·S`` less the known products.

        With a lone product the exact expression ``eff·S``; with several, the remainder
        of the sum (#130).
        """
        miss = total.missing_products[0]
        known_P = [i for i in legs.products if i != miss]
        f_P = legs.eff * total.value
        s_terms = [legs.eff * total.sigma, total.eff_term]
        if known_P:
            f_P = f_P - float(sum(f[i] for i in known_P))
            s_terms += [sigma[i] for i in known_P]
        return f_P, lp_combine(s_terms + [legs.eps * abs(f_P)], self.p)

    def primary(self, f: np.ndarray, sigma: np.ndarray, legs: RecipeLegs,
                total: SourceTotal) -> tuple[float, float]:
        """Value and σ of the lone missing primary input: ``S`` less every known input.

        Secondaries and imports are pooled when known and 0 when missing, never written
        by the recipe, so they are subtracted off the recovered ``S`` as well.
        """
        known = total.known_primary
        f_i = total.value - float(sum(f[j] for j in known)) \
            - total.secondary_sum - total.import_sum
        s_i = lp_combine(
            [total.sigma] + [sigma[j] for j in known] + total.secondary_sigma
            + total.import_sigma + [legs.eps * abs(f_i)], self.p,
        )
        return f_i, s_i

    def waste(self, f: np.ndarray, sigma: np.ndarray, legs: RecipeLegs,
              total: SourceTotal, w: int,
              *, sigma_floor: float | None = None) -> tuple[float, float]:
        """Value and σ of the lone missing waste ``w``: ``(1−eff)·S`` less known wastes.

        ``sigma_floor`` lifts σ to at least that value: the resolution σ of an eff-less
        signed stock-change leg, whose exact zero would otherwise be a hidden pin (#36,
        ADR 0041 am.).
        """
        eff = legs.eff
        f_w = (1.0 - eff) * total.value - float(
            sum(f[x] for x in legs.wastes if x != w and not np.isnan(f[x])))
        s_w = lp_combine(
            [(1.0 - eff) * total.sigma, total.eff_term, legs.eps * abs(f_w)], self.p)
        if sigma_floor is not None:
            s_w = max(s_w, sigma_floor)
        return f_w, s_w

    # -- flow balance and Mass twin ----------------------------------------

    def balance(self, sigma: np.ndarray, sources) -> float:
        """σ of a flow-node balance fill: the Lp combination of its sources' σ."""
        return lp_combine([sigma[x] for x in sources], self.p)

    def mass_twin(self, sigma_cc: float, f_mass: float, conc: float,
                  sigma_conc: float) -> float:
        """σ of a Mass twin ``Mass = CC / conc``.

        The Lp combination of ``σ_CC/conc`` and ``|Mass|·σ_conc/conc``.
        """
        return lp_combine(
            [sigma_cc / conc, abs(f_mass) * sigma_conc / conc], self.p)
