"""
flow_node_balance.py
====================
Prior-consistency check at Flow nodes, shared by Stage 2 and Stage 3.

A Flow node carries a **hard** mass balance (``sense = "eq"``, ``is_hard``): its
inflow (``Process→Flow``) must equal its outflow (``Flow→Process`` +
``Flow→SB``). Two *scale totals* (ADR 0006) sit on either side of that
balance — ``supplytotout`` on the inflow, ``usetotout`` on the outflow —
each anchored tightly at ``σ_c = ANCHOR_CV·|c|``.

When the two prior sums disagree, the balance cannot honour both anchors and
the solver must violate one. Because ``σ_c`` scales with ``|c|``, the *smaller*
side is the cheaper anchor to satisfy, so the solver collapses the node to the
smaller prior — even when that prior is the less trustworthy of the two. A
**contradicted flow node** is where this happens: the node's own priors, not
the reconciliation, are inconsistent.

Worked example: an inflow prior of 100 and an outflow prior of 10, both anchored at
``σ_c = 0.02·|c|``, so σ_c is 2.0 against 0.2. Honouring the inflow costs a residual
of 90 over 0.2 (z = 450); collapsing to the outflow costs 90 over 2.0 (z = 45). The
solver takes the cheaper way and the node collapses to 10.

This module only *detects* the contradiction. Callers decide the policy; see
ADR 0019 (the outflow side loses anchor authority via σ).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .relation.param_relation import expand_edge_index

# Outflow below this fraction of inflow ⇒ the node's priors are contradicted.
K_CLOSE = 0.5
# Nodes below this inflow (kt CC: the content valuation) are noise, not a contradiction worth pricing.
MIN_INFLOW_KT = 1.0


def flow_node_balance(acc, agg_result, valuation: str | None = None,
                      ei: pd.DataFrame | None = None) -> pd.DataFrame:
    """Sum the inflow and outflow priors of each Flow node.

    Uses ``f_agg`` — the Stage-2 prior — not the posterior.

    Parameters
    ----------
    acc : AccountingStructure
        The accounting structure; its ``edge_index`` and ``node_index`` give the edges.
    agg_result : AggregationResult
        The Stage-2 aggregation whose ``f_agg`` is summed.
    valuation : str or None, default None
        The valuation to sum; ``None`` means the content valuation
        (``acc.valuation_roles.content``).
    ei : pandas.DataFrame or None, default None
        The expanded edge index when the caller holds one; ``None`` expands it here.

    Returns
    -------
    pandas.DataFrame
        Columns ``sector, region, time, inflow, outflow, ratio``
        (``ratio = outflow/inflow``), one row per node with inflow > 0.

    Raises
    ------
    ValueError
        If ``f_agg`` is NaN on any edge of the valuation: a not-covered edge would
        read as 0 and make a node look contradicted. The flat prior fills every edge
        before Stage 2 ends.
    """
    if valuation is None:
        valuation = acc.valuation_roles.content
    if ei is None:
        ei = expand_edge_index(acc.edge_index, acc.node_index)
    f = np.asarray(agg_result.f_agg, dtype=float)
    ei = ei[ei["valuation"].eq(valuation)].copy()
    n_nan = int(np.isnan(f[ei["edge_id"].to_numpy()]).sum())
    if n_nan:
        raise ValueError(f"flow_node_balance: f_agg is NaN on {n_nan} {valuation!r} "
                         "edge(s); the prior must be complete")
    ei["f"] = f[ei["edge_id"].to_numpy()]

    inflow = (ei[ei["entity_from"].eq("Process") & ei["entity_to"].eq("Flow")]
              .groupby(["sector_to", "region_to", "time"])["f"].sum())
    outflow = (ei[ei["entity_from"].eq("Flow")]
               .groupby(["sector_from", "region_from", "time"])["f"].sum())
    inflow.index.names = outflow.index.names = ("sector", "region", "time")

    out = pd.concat([inflow.rename("inflow"), outflow.rename("outflow")],
                    axis=1).fillna(0.0).reset_index()
    out = out[out["inflow"] > 0].copy()
    out["ratio"] = out["outflow"] / out["inflow"]
    return out


def contradicted_flow_nodes(
    acc,
    agg_result,
    sectors: tuple[str, ...],
    k: float = K_CLOSE,
    min_inflow: float = MIN_INFLOW_KT,
    valuation: str | None = None,
    ei: pd.DataFrame | None = None,
) -> tuple[set, pd.DataFrame]:
    """Find the Flow nodes whose outflow prior cannot honour their inflow prior.

    The test is sector-generic, but acting on a node is a policy decision made per
    sector (ADR 0019), so ``sectors`` restricts which flow sectors are judged.

    Parameters
    ----------
    acc : AccountingStructure
        The accounting structure.
    agg_result : AggregationResult
        The Stage-2 aggregation whose ``f_agg`` is summed.
    sectors : tuple of str
        The flow sectors to judge.
    k : float, default K_CLOSE
        A node is contradicted when its outflow is below ``k`` times its inflow.
    min_inflow : float, default ``MIN_INFLOW_KT``
        Nodes with an inflow at or below this value are not judged.
    valuation : str or None, default None
        The valuation to sum; ``None`` means the content valuation.
    ei : pandas.DataFrame or None, default None
        A pre-expanded edge index, passed through to :func:`flow_node_balance`.

    Returns
    -------
    keys : set of tuple
        The ``(sector, region, time)`` of each contradicted node.
    report : pandas.DataFrame
        The failing rows of :func:`flow_node_balance`, sorted by ``ratio``.
    """
    bal = flow_node_balance(acc, agg_result, valuation=valuation, ei=ei)
    bad = bal[bal["sector"].isin(sectors)
              & (bal["inflow"] > min_inflow)
              & (bal["outflow"] < k * bal["inflow"])].copy()
    keys = set(map(tuple, bad[["sector", "region", "time"]].to_numpy()))
    return keys, bad.sort_values("ratio")
