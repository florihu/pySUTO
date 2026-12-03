"""
emit.py
=======
Relation → constraint rows: the one adapter from :class:`~pysuto.relation.relation.Relation`
to a :class:`~pysuto.constraints.base.ConstraintBlock`. What varies with the year
(``gated``, prior ``rules``) is declared here and read by
:func:`pysuto.constraints.activation.rows_at`.

Public API
----------
emit(relations, n_edges, gated=, rules=)         Relations → ConstraintBlock
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from pysuto.relation.relation import Relation

from .base import ConstraintBlock, _empty_block
from .naming import SENSE_EQ, SENSE_LE, build_constraint_id, empty_row_meta_dict


def _switchable(r: Relation) -> bool:
    """A soft ``eq`` and a hard ``le`` row can be switched off in a year."""
    return r.hard == (r.sense == SENSE_LE)


def emit(relations: list[Relation], n_edges: int, *, gated: bool = False,
         keep_untimed: bool = False, rules: tuple = ()) -> ConstraintBlock:
    """Emit ``relations`` as rows of one block, in the given order.

    ``G`` carries each relation's coefficients at its edges; ``c`` its ``rhs``;
    ``σ_c`` is 0 on a hard relation and ``sigma`` on a soft one; ``row_meta`` holds the
    ``constraint_id`` composed from ``type``/``variant``/``specs``/``time`` and the
    relation's own ``meta`` columns. Raises ``ValueError`` on a ``sense`` other than
    ``eq``/``le``. No relations → a zero-row block.

    Parameters
    ----------
    relations : list of Relation
        The rows, in row order.
    n_edges : int
        Width of ``G``.
    gated : bool
        Switch every row off in the years other than its ``time``
        (:func:`~pysuto.constraints.activation.rows_at`). Raises ``ValueError`` on a row
        that is not a soft ``eq`` or a hard ``le`` row, and on a row without a ``time``.
    keep_untimed : bool
        With ``gated``: a row without a ``time`` stays active in every year instead of
        raising (the per-year partition rejects it later).
    rules : tuple
        The prior rules of the block, their ``rows`` indexing ``relations``.

    Returns
    -------
    ConstraintBlock
    """
    if not relations:
        return _empty_block(n_edges)
    M = len(relations)
    untimed = np.array([r.time is None for r in relations], dtype=bool)
    if gated:
        fixed = [r for r in relations if not _switchable(r)]
        if fixed:
            raise ValueError(
                f"emit(gated=True): relation {fixed[0].type}/{fixed[0].variant} "
                f"(sense={fixed[0].sense!r}, hard={fixed[0].hard}) cannot be switched "
                f"off; only a soft eq and a hard le row can")
        if untimed.any() and not keep_untimed:
            raise ValueError("emit(gated=True): a gated row needs a time; "
                             f"{int(untimed.sum())} relation(s) have none")
    # repeat counts are intp: np.repeat refuses int64 where intp is 32 bits (wasm32)
    lens = np.fromiter((len(r.edges) for r in relations), dtype=np.intp, count=M)
    rows = np.repeat(np.arange(M, dtype=np.int64), lens)
    cols = np.concatenate([np.asarray(r.edges, dtype=np.int64) for r in relations])
    vals = np.concatenate([np.asarray(r.coefficients, dtype=np.float64)
                           for r in relations])
    meta_list = []
    for r in relations:
        if r.sense not in (SENSE_EQ, SENSE_LE):
            raise ValueError(f"Relation {r.type}/{r.variant}: unknown sense {r.sense!r}")
        meta = empty_row_meta_dict()
        meta.update({
            "constraint_id": build_constraint_id(
                                r.type, r.variant, *r.specs, year=r.time),
            "type":          r.type,
            "variant":       r.variant,
            "is_hard":       bool(r.hard),
            "sense":         r.sense,
            "time":          r.time,
            "valuation":     r.valuation,
            **r.meta,
        })
        meta_list.append(meta)
    return ConstraintBlock(
        G_rows   = sp.csr_matrix((vals, (rows, cols)), shape=(M, n_edges)),
        c        = np.array([r.rhs for r in relations], dtype=np.float64),
        sigma_c  = np.array([0.0 if r.hard else r.sigma for r in relations],
                            dtype=np.float64),
        row_meta = pd.DataFrame(meta_list),
        gated    = ~untimed if gated else None,
        rules    = tuple(rules),
    )
