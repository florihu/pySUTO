"""
lp.py
=====
Pure-math Lp / power-mean σ combiner.

Single source of truth for ( Σ |x_i|^p )^(1/p) used across Stage 1 / 2 / 3.
Imported by the Lp-combining imputers (fill, time, network), the Stage-2
aggregation and the Stage-3 σ builders. ``P_DEFAULT`` is the one definition of the
library's default exponent; a case's ``P_PROP`` knob overrides it (copper's:
``scripts/copper.py``). Stage 1's propagation (``UncertaintyMixin``, ``feedpipe``)
keeps its sparse-matrix form of the sum, which is not an axis sum of one array.
"""

from __future__ import annotations

import numpy as np

P_DEFAULT: float = 1.3

def lp_combine(values, p: float) -> float:
    """Combine values by the power mean ``( Σ |x_i|^p )^(1/p)``.

    With p=2 this matches Gaussian quadrature. With p<2 large terms are
    weighted relatively less, suppressing σ inflation when source σ values
    have correlated structure. The pySUTO range is p ∈ [1.1, 1.5]; the shipped
    value is ``P_DEFAULT`` (every caller passes ``p``).

    Parameters
    ----------
    values : array_like
        The terms ``x_i``, any shape; they are flattened by the sum.
    p : float
        Exponent of the power mean.

    Returns
    -------
    float
        The combined value; 0.0 when ``values`` is empty or sums to zero.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    s = float(np.sum(np.abs(arr) ** p))
    if s <= 0.0:
        return 0.0
    return s ** (1.0 / p)


def lp_combine_axis(array, p: float, axis=None):
    """Combine an array by the power mean ``( Σ |x_i|^p )^(1/p)`` along ``axis``.

    The vectorised twin of :func:`lp_combine` (same ``np.sum(np.abs(x) ** p)``
    followed by ``** (1/p)``, no zero short-circuit: an all-zero axis gives 0.0).
    Bit-identical to the inline sums it replaces for the pySUTO range
    p ∈ [1.1, 1.5]; at p = 2 ``** 0.5`` takes numpy's sqrt path, which can differ
    from ``np.power`` by one ulp.

    Parameters
    ----------
    array : array_like
        The terms ``x_i``.
    p : float
        Exponent of the power mean.
    axis : int or None, default None
        Axis to combine along; ``None`` combines the whole array.

    Returns
    -------
    numpy.ndarray or numpy.float64
        The combined values; a numpy scalar when ``axis`` is ``None``.
    """
    arr = np.asarray(array, dtype=float)
    return np.sum(np.abs(arr) ** p, axis=axis) ** (1.0 / p)
