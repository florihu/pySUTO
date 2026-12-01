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

Worked example (Round D, Russia Matte 1995): inflow prior 545.0 kt CC (ICSG
concentrate use) vs outflow prior 50.8 (ICSG refining feed, under-reported).
σ_c is 9.3 vs 0.86, so honouring the inflow costs z ≈ 574 while collapsing to
the outflow costs z ≈ 53 — Russia's smelting chain collapses.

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
    """Per (sector, region, time) Flow-node inflow vs outflow prior sums.

    Returns a frame with columns ``sector, region, time, inflow, outflow,
    ratio`` (``ratio = outflow/inflow``), one row per node with inflow > 0.
    Uses ``f_agg`` — the Stage-2 prior — not the posterior. ``valuation=None``
    means the content valuation (``acc.valuation_roles.content``). ``ei`` is the
    expanded edge index when the caller holds one (default: expanded here).

    Raises
    ------
    ValueError  if ``f_agg`` is NaN on any edge of the valuation: a not-covered edge
                would read as 0 and make a node look contradicted.  The flat prior
                fills every edge before Stage 2 ends.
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
    """Flow nodes whose outflow prior cannot honour their inflow prior.

    Returns ``(keys, report)`` where ``keys`` is a set of
    ``(sector, region, time)`` and ``report`` is the failing rows of
    :func:`flow_node_balance`. ``sectors`` restricts which flow sectors are
    judged — the test itself is sector-generic, but acting on a node is a
    policy decision made per sector (ADR 0019 acts on Matte only). ``ei`` is an
    optional pre-expanded edge index, passed through to :func:`flow_node_balance`.
    """
    bal = flow_node_balance(acc, agg_result, valuation=valuation, ei=ei)
    bad = bal[bal["sector"].isin(sectors)
              & (bal["inflow"] > min_inflow)
              & (bal["outflow"] < k * bal["inflow"])].copy()
    keys = set(map(tuple, bad[["sector", "region", "time"]].to_numpy()))
    return keys, bad.sort_values("ratio")
