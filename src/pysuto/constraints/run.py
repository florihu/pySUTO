"""
run.py
======
``ConstraintRun`` — the persisted output of one :class:`ConstraintEngine`
run. Saved to disk by :class:`ConstraintRunRegistry`
(in :mod:`pysuto.registry`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from pysuto.lp import P_DEFAULT


@dataclass
class ConstraintRun:
    """Full output of one ``ConstraintEngine.run()`` call.

    Parameters
    ----------
    G : scipy.sparse.csr_matrix
        Shape ``(M × E)``, the monolithic constraint matrix (every period).
    row_meta : pandas.DataFrame
        One row per G row (constraint_id, type, is_hard, sense, time).
    a0 : numpy.ndarray
        Shape ``(E,)``, the Stage-2 ``f_agg`` (time-replicated global vector). The
        optimiser prior lives per period as ``timestep_data[t]["a_prior"]`` (see
        ``a_prior_global``).
    sigma_a : numpy.ndarray
        Shape ``(E,)``, ``sigma_agg``.
    u : numpy.ndarray
        Shape ``(E,)``, the flow upper bounds.
    l : numpy.ndarray
        Shape ``(E,)``, the flow lower bounds.
    timestep_data : dict
        Maps a timestep label to ``{"c": ..., "sigma_c": ..., "a_prior": ...}``, where
        ``a_prior`` is the per-period cold seed (``f_agg`` sliced to the year's edges,
        ``cols_t`` order).
    run_id : str
        The unique identifier.
    acc_id : str
        The id of the accounting structure.
    agg_id : str
        The id of the aggregation result (if available).
    created_at : str
        ISO timestamp.
    label : str, default ""
        A free label of the run.
    _p : float, optional
        The Lp exponent the run was built with. The default is ``P_DEFAULT``.
    G_blocks : dict, default {}
        Maps ``t`` to the sparse ``(M_t × E_t)`` per-t partition of ``G``, with columns
        restricted to the edges whose ``acc.edge_index.time == t``. No builder couples
        edges across time, so ``G`` is exactly block-diagonal by ``t`` and the
        partition is lossless.
    edge_cols_by_t : dict, default {}
        Maps ``t`` to the numpy array of the global edge ids belonging to ``t``.
    acc_ref : dict, default {}
        The acc input entry ``{id, version, ...}`` the run was built on (sidecar
        ``parents.inputs.acc``); empty for an in-memory run.
    """
    G:              sp.csr_matrix
    row_meta:       pd.DataFrame
    a0:             np.ndarray
    sigma_a:        np.ndarray
    u:              np.ndarray
    l:              np.ndarray
    timestep_data:  dict
    run_id:         str
    acc_id:         str
    agg_id:         str
    created_at:     str
    label:          str = ""
    _p:             float = P_DEFAULT
    G_blocks:       dict = field(default_factory=dict)
    edge_cols_by_t: dict = field(default_factory=dict)
    acc_ref:        dict = field(default_factory=dict)

    @property
    def a_prior_global(self) -> np.ndarray:
        """Global (E,) cold prior reconstructed from per-period ``a_prior``.

        Scatters each period's cold seed ``timestep_data[t]["a_prior"]`` (over
        ``edge_cols_by_t[t]``) into one E-length vector. Equals ``a0``
        (= Stage-2 f_agg) on every edge of a partitioned period — a convenience
        accessor for readers that want the prior as a single global vector
        (uncprop, constraint-stage diagnostics). A run without a partition or
        without a period's ``a_prior`` raises.
        """
        if not self.edge_cols_by_t:
            raise ValueError(f"constraint run {self.run_id!r} has no per-period partition, "
                             "so it has no per-period cold prior")
        out = np.zeros(self.G.shape[1], dtype=float)
        for t, cols in self.edge_cols_by_t.items():
            out[np.asarray(cols)] = self.timestep_data[t]["a_prior"]
        return out

