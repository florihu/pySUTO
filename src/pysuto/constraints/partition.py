"""
partition.py
============
Per-year partition of the Stage 3 constraint matrix ``G``. No builder couples edges across
years, so ``G`` is block-diagonal by time; the solver and uncprop consume the blocks to
skip the dead columns of every per-year solve. The partition is strict: it raises on any
cross-year nonzero and on any row that belongs to no year block.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def partition_G_by_time(
    G:          sp.csr_matrix,
    row_meta:   pd.DataFrame,
    edge_index: pd.DataFrame,
    timesteps:  list,
) -> tuple[dict, dict]:
    """
    Slice the monolithic constraint matrix G into one block per timestep.

    Returns
    -------
    G_blocks       : dict t → sp.csr_matrix of shape (rows_for_t, cols_for_t)
    edge_cols_by_t : dict t → np.ndarray of global edge_ids for t

    Safety: each row's non-zero columns must lie entirely within its own time
    bucket — this is the "no cross-time coupling" invariant. Violations raise
    ValueError with the offending row id. Every row must also carry a year the
    structure has edges for: a row with ``time=None`` (a wildcard-time CSV sum)
    or an unknown year belongs to no block and raises rather than being dropped.
    """
    if "time" in row_meta.columns and len(row_meta):
        row_time = row_meta["time"].astype(str).to_numpy()
    else:
        row_time = np.array([], dtype=str)
    col_time = edge_index["time"].astype(str).to_numpy()
    G_csr    = G.tocsr() if not sp.isspmatrix_csr(G) else G

    # Coverage: a row whose time is no year of the structure (None from a
    # wildcard-time CSV sum, or a year with no edges) lands in no block and
    # would vanish from every per-year solve without a trace — reject it (#51).
    uncovered = ~np.isin(row_time, np.unique(col_time))
    if uncovered.any():
        bad_ids = row_meta["constraint_id"].to_numpy()[uncovered]
        raise ValueError(
            f"partition_G_by_time: {int(uncovered.sum())} rows carry a time "
            f"that is no year of the accounting structure "
            f"(first constraint_ids: {bad_ids[:5].tolist()}). Such a row falls "
            f"in no year block and would be silently dropped from every "
            f"per-year solve; a wildcard-time CSV sum is rejected because it "
            f"would couple years."
        )

    G_blocks:       dict[str, sp.csr_matrix] = {}
    edge_cols_by_t: dict[str, np.ndarray]    = {}

    for t in timesteps:
        t_str  = str(t)
        rows_t = np.where(row_time == t_str)[0]
        cols_t = np.where(col_time == t_str)[0]

        G_sliced = G_csr[rows_t][:, cols_t].tocsr()

        if rows_t.size:
            full_row_slice = G_csr[rows_t]
            cross_time_nnz = full_row_slice.nnz - G_sliced.nnz
            if cross_time_nnz:
                bad_rows_global = rows_t[
                    np.diff(full_row_slice.indptr) != np.diff(G_sliced.indptr)
                ]
                raise ValueError(
                    f"partition_G_by_time: {cross_time_nnz} non-zero entries "
                    f"lie outside the time-{t_str} column bucket "
                    f"(offending global rows: {bad_rows_global[:5].tolist()}...). "
                    f"This violates the 'no cross-time coupling' invariant."
                )

        G_blocks[t_str]       = G_sliced
        edge_cols_by_t[t_str] = cols_t

    return G_blocks, edge_cols_by_t
