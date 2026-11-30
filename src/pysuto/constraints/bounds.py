"""
bounds.py
=========
The two Stage 3 edits of the flow bounds ``[l, u]`` that the QP reads next to the
builders' rows: the prior box ``a₀ ± k·σ_a`` and the pin of no-data edges to ``[0, 0]``
(ADR 0013 amendment 1). Neither widens an existing bound: the box returns new
arrays, the pin writes into the arrays it is given.
"""

from __future__ import annotations

import numpy as np

from pysuto.logging import get_logger

_log = get_logger(__name__)


def apply_prior_box(l, u, a0, sigma_a, k):
    """Tighten flow bounds to ``a₀ ± k·σ_a`` on edges with a real prior.

    Grafts the RAS scale-floor onto the QP box (Lenzen 2009: the balanced
    estimate can never go more than ~kσ below ``a₀``), preventing the
    homogeneous collapse to ``l`` while keeping the σ_a-weighted quadratic
    objective intact. Edges with ``a₀ = 0`` (FlatPrior — no prior
    information) keep their original ``[l, u]`` so the box does not pin
    genuinely-unknown edges to zero. The box never *widens* an existing
    bound; where a tighter box would invert a single edge (``u < l``, e.g.
    a prior that already violates its own sign bound) that edge reverts to
    its original ``[l, u]`` so only the meaningful *cross-constraint*
    infeasibility (e.g. an incoherent ratio pair) surfaces, not spurious
    single-edge empties. That revert is a deliberate coercion, counted in the log; the
    knob is off in copper (``PRIOR_BOX_K = None``). ``k`` falsy or ≤ 0 returns
    ``(l, u)`` unchanged. Returns new ``(l, u)``.
    """
    if not k or k <= 0:
        return l, u
    has_prior = a0 != 0.0
    lo = a0 - k * sigma_a
    hi = a0 + k * sigma_a
    l_new, u_new = l.copy(), u.copy()
    l_new[has_prior] = np.maximum(l[has_prior], lo[has_prior])
    u_new[has_prior] = np.minimum(u[has_prior], hi[has_prior])
    conflict = u_new < l_new
    l_new[conflict] = l[conflict]
    u_new[conflict] = u[conflict]
    _log.info(
        "Prior box (k=%.2f): tightened bounds on %d/%d edges with a prior "
        "(%d reverted to avoid single-edge u<l)",
        k, int(has_prior.sum() - conflict.sum()), int(has_prior.sum()),
        int(conflict.sum()),
    )
    return l_new, u_new


def pin_to_zero(l, u, mask):
    """``(l, u)`` with ``l = u = 0`` on the edges of ``mask``, in place: "no feed data ⇒
    no flow" for the genuine no-data leaves (ADR 0013)."""
    l[mask] = 0.0
    u[mask] = 0.0
    _log.info("Pin flat-prior zeros: %d edges pinned to [0,0]", int(mask.sum()))
    return l, u
