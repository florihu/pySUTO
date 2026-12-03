"""
base.py
=======
Shared building blocks for the constraint subpackage:

* :class:`ConstraintBlock`     — sparse block of constraint rows from one builder.
* :func:`_empty_block`         — zero-row block (used by every builder + engine).
* :func:`concat_blocks`        — the engine's one stack of the builders' blocks.
* :class:`BaseConstraintBuilder` — abstract base for every builder.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .naming import ROW_META_COLS


# =============================================================================
# ConstraintBlock  — output of a single builder
# =============================================================================

@dataclass
class ConstraintBlock:
    """Sparse block of constraint rows from one builder.

    Parameters
    ----------
    G_rows : scipy.sparse.csr_matrix
        Shape ``(M_k × E)``.
    c : numpy.ndarray
        Shape ``(M_k,)``, the right-hand-side values.
    sigma_c : numpy.ndarray
        Shape ``(M_k,)``, the per-row uncertainty (0 for hard constraints).
    row_meta : pandas.DataFrame
        One row per G row; columns are the canonical
        :data:`pysuto.constraints.naming.ROW_META_COLS` (constraint_id, type, name,
        is_hard, sense, time, valuation, sector/region, and the ratio
        num_*/denom_* fields), uniform across builders.
    gated : numpy.ndarray or None, default None
        Shape ``(M_k,)``, bool. A gated row is switched off in every year but its
        ``row_meta["time"]`` (``pysuto.constraints.activation.rows_at``);
        ``None`` gates no row.
    rules : tuple, default ()
        Prior rules (``pysuto.constraints.activation``) that set the ``c`` /
        ``σ_c`` of their rows from the prior ``f_agg`` / ``σ_agg`` in each year;
        the rows' ``rows`` index this block.
    """
    G_rows:   sp.csr_matrix
    c:        np.ndarray
    sigma_c:  np.ndarray
    row_meta: pd.DataFrame
    gated:    Optional[np.ndarray] = None
    rules:    tuple = ()


def _empty_block(n_edges: int) -> ConstraintBlock:
    return ConstraintBlock(
        G_rows   = sp.csr_matrix((0, n_edges)),
        c        = np.empty(0),
        sigma_c  = np.empty(0),
        row_meta = pd.DataFrame(columns=ROW_META_COLS),
    )



def concat_blocks(blocks: list[ConstraintBlock], n_edges: int) -> ConstraintBlock:
    """Stack ``blocks`` in order into one; the gates and the prior rules of each follow
    their rows. No rows → a zero-row block."""
    non_empty = [b for b in blocks if b.G_rows.shape[0] > 0]
    if not non_empty:
        return _empty_block(n_edges)
    sizes   = [b.G_rows.shape[0] for b in non_empty]
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    gated   = None
    if any(b.gated is not None for b in non_empty):
        gated = np.concatenate([np.zeros(m, dtype=bool) if b.gated is None else b.gated
                                for b, m in zip(non_empty, sizes)])
    return ConstraintBlock(
        G_rows   = sp.vstack([b.G_rows for b in non_empty], format="csr"),
        c        = np.concatenate([b.c for b in non_empty]),
        sigma_c  = np.concatenate([b.sigma_c for b in non_empty]),
        row_meta = pd.concat([b.row_meta for b in non_empty], ignore_index=True),
        gated    = gated,
        rules    = tuple(rule.shifted(int(o)) for b, o in zip(non_empty, offsets)
                         for rule in b.rules),
    )


# =============================================================================
# BaseConstraintBuilder
# =============================================================================

class BaseConstraintBuilder(ABC):
    """
    Abstract base for all constraint builders.

    build() — the builder's rows as one :class:`ConstraintBlock`, built once per run.
              ``G`` and the row identity never change across timesteps; what varies
              with the year or the prior is on the block (``gated``, ``rules``) and is
              read by :func:`pysuto.constraints.activation.rows_at`.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        old = [n for n in ("build_static", "build_dynamic") if n in cls.__dict__]
        if old:
            raise TypeError(
                f"{cls.__name__} defines {' and '.join(old)}, which no builder reads "
                f"any more: implement build(acc_struct) -> ConstraintBlock instead")

    @abstractmethod
    def build(self, acc_struct) -> ConstraintBlock:
        """Build the rows of the builder, once per run.

        Parameters
        ----------
        acc_struct : AccountingStructure
            The structure the rows are built for.

        Returns
        -------
        ConstraintBlock
            The rows of the builder.
        """
        ...
