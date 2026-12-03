"""screens.py
==========
Stage 2 σ screens of the case's pre/post-imputation hooks: size-damped
bilateral-leg σ (ADR 0017), the outlier-leg plausibility screen and the
contradicted-node screen (ADR 0019).

The functions hold no case label: sector labels (``sectors``, the ``a_ref_override``
keys), thresholds (``gamma``, ``cv_cap``, ``k``, ``cv``) and parameter files are
arguments the case passes. The valuations are read as roles
(``acc.valuation_roles.gross`` / ``.content``, ADR 0034); the ``"Flow"`` and
``"Process"`` node entities are the accounting structure's own vocabulary, as in the
rest of ``pysuto.impute``.

The screens share one :class:`ScreenContext`, built from ``(acc, agg_result)`` once
per hook, and write ``agg_result.sigma_agg`` only through ``ScreenContext.set_sigma``.
A context reads ``f_agg`` and ``coverage`` at build time: the hook that runs after
imputation builds its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pysuto.flow_node_balance import K_CLOSE, contradicted_flow_nodes
from pysuto.relation.param_relation import (conc_for, conc_nominal_lookup, conc_sectors,
                                            expand_edge_index)


@dataclass
class ScreenContext:
    """What the σ screens read of an aggregation result, computed once.

    ``set_sigma`` is the only write to ``agg_result.sigma_agg``.

    Parameters
    ----------
    acc : AccountingStructure
        The accounting structure the context reads.
    agg_result : AggregationResult
        The aggregation result the context reads.
    ei : pandas.DataFrame
        The expanded edge index, one row per edge.
    eid : numpy.ndarray
        ``ei["edge_id"]``.
    cov : numpy.ndarray
        The coverage mask, bool, indexed by edge id.
    f : numpy.ndarray
        The prior ``f_agg``, indexed by edge id; valid only where ``cov`` is true
        (NaN reads as 0 elsewhere).
    _bilateral_gross : numpy.ndarray or None, default None
        The cache of :meth:`bilateral_gross`; leave it unset.
    """

    acc: object
    agg_result: object
    ei: pd.DataFrame
    eid: np.ndarray
    cov: np.ndarray
    f: np.ndarray
    _bilateral_gross: np.ndarray | None = None

    @classmethod
    def build(cls, acc, agg_result) -> "ScreenContext":
        """Read the expanded edge index and the prior of an aggregation result.

        Parameters
        ----------
        acc : AccountingStructure
            The accounting structure.
        agg_result : AggregationResult
            The aggregation result; its ``f_agg`` and ``coverage`` are read now.

        Returns
        -------
        ScreenContext
            The context.
        """
        ei = expand_edge_index(acc.edge_index, acc.node_index)
        return cls(acc=acc, agg_result=agg_result, ei=ei,
                   eid=ei["edge_id"].to_numpy(),
                   cov=np.asarray(agg_result.coverage, dtype=bool),
                   f=np.nan_to_num(np.asarray(agg_result.f_agg, dtype=float)))

    def bilateral_gross(self) -> np.ndarray:
        """Mark the covered Flow-origin cross-region legs of the gross valuation.

        A final-demand product's bilateral legs are Flow→SB. The mask is computed on
        first use; callers do not modify the returned array.

        Returns
        -------
        numpy.ndarray
            Bool, one entry per row of ``ei``.
        """
        if self._bilateral_gross is None:
            self._bilateral_gross = self._compute_bilateral_gross()
        return self._bilateral_gross

    def _compute_bilateral_gross(self) -> np.ndarray:
        ei = self.ei
        return (self.cov[self.eid]
                & ei["entity_from"].eq("Flow").to_numpy()
                & (ei["region_from"] != ei["region_to"]).to_numpy()
                & ei["valuation"].eq(self.acc.valuation_roles.gross).to_numpy())

    def set_sigma(self, ids: np.ndarray, sigma) -> None:
        """Set ``agg_result.sigma_agg[ids]``: the screens' only σ write.

        Parameters
        ----------
        ids : numpy.ndarray
            The edge ids to set.
        sigma : float or numpy.ndarray
            The new σ, one value or one per id.
        """
        self.agg_result.sigma_agg[ids] = sigma


def damp_leg_sigma(sc, gamma, cv_cap, logger, a_ref_override=None):
    """Size-damp σ on covered bilateral Flow-origin gross-mass legs (ADR 0017).

    σ_e = cv_e · a_ref(sector)^(1−γ) · a_e^γ with a_ref = the sector's median
    covered bilateral leg ``|f|``, pooled over years; resulting cv capped at
    cv_cap. Runs BEFORE the outlier screen, whose inflation overrides it.

    Parameters
    ----------
    sc : ScreenContext
        The context; ``sc.set_sigma`` receives the damped σ.
    gamma : float or None
        The size exponent; ``None`` or a value of 1 or more disables the damping.
    cv_cap : float
        The cap on the damped σ as a multiple of ``|f|``.
    logger : logging.Logger
        Receives the log lines.
    a_ref_override : dict or None, default None
        ``{sector: a_ref}`` pinned reference sizes, which replace the median of the
        run (ADR 0027).
    """
    if gamma is None or gamma >= 1.0:
        logger.info("B  leg-σ damping disabled (gamma=%s)", gamma)
        return
    sigma_agg = sc.agg_result.sigma_agg
    f = sc.f
    # entity_from Flow, any destination — a final-demand product's bilateral
    # legs are Flow→SB, matching the outlier screen's population.
    bilat = sc.bilateral_gross() & (np.abs(f[sc.eid]) > 0)
    legs = sc.ei[bilat]
    n_damped = 0
    for sector, grp in legs.groupby("sector_from"):
        ids = grp["edge_id"].to_numpy()
        a = np.abs(f[ids])
        a_ref_run = float(np.median(a))
        # ADR 0027: across a measurement series the reference size is pinned to
        # the predecessor run's, so a change in the leg population cannot
        # re-price every leg in the sector under cover of the structural change.
        a_ref = float((a_ref_override or {}).get(sector, a_ref_run))
        if a_ref_override and sector in a_ref_override:
            logger.info("B  leg-σ damping %-12s a_ref PINNED %.4g kt "
                        "(this run would use %.4g)", sector, a_ref, a_ref_run)
        if a_ref <= 0:
            continue
        cv0 = sigma_agg[ids] / a
        sigma = cv0 * a_ref ** (1.0 - gamma) * a ** gamma
        sigma = np.minimum(sigma, cv_cap * a)          # σ-cap on tiny legs
        sc.set_sigma(ids, sigma)
        n_damped += len(ids)
        logger.info(
            "B  leg-σ damping %-12s a_ref=%.1f kt  n=%d  cv %0.3f–%0.3f "
            "(pedigree cv med %.3f)",
            sector, a_ref, len(ids), float(np.min(sigma / a)),
            float(np.max(sigma / a)), float(np.median(cv0)))
    logger.info("B  leg-σ damping: gamma=%.2f cv_cap=%.2f — %d legs damped",
                gamma, cv_cap, n_damped)


def screen_outlier_trade_legs(sc, conc_csv: str, logger,
                               grade_csv: str | None = None, *, k: float, cv: float):
    """σ-inflate implausible bilateral gross-mass legs.

    Per (flow sector, exporter region, year): implied content exports =
    Σ covered bilateral Flow→* gross legs · conc_nominal(sector); reference =
    Σ covered Process→Flow content edges into that exporter's flow node (reported
    production) + implied content imports (Σ covered bilateral gross legs into the
    region · conc_nominal), so re-exporters are judged against what they
    actually receive. Groups without covered production stay unjudged (the
    transit-region population; the case chooses ``k`` with that in mind).
    Ratio > k ⇒ every covered bilateral gross leg
    of that group gets ``sigma_agg = cv·|f_agg|``.

    Parameters
    ----------
    sc : ScreenContext
        The context; ``sc.set_sigma`` receives the inflated σ.
    conc_csv : str
        The params CSV of the concentrations.
    logger : logging.Logger
        Receives the log lines.
    grade_csv : str or None, default None
        A params CSV of grades layered over ``conc_csv``.
    k : float
        The ratio above which a group is flagged.
    cv : float
        The relative σ of an inflated leg.

    Returns
    -------
    pandas.DataFrame
        The report of the flagged groups only; an empty frame if none.
    """
    acc, ei, eid, f = sc.acc, sc.ei, sc.eid, sc.f

    conc_lookup = conc_nominal_lookup(*[c for c in (conc_csv, grade_csv) if c],
                                      gross=acc.valuation_roles.gross)
    sectors = conc_sectors(conc_lookup)

    bilat = sc.bilateral_gross() & ei["sector_from"].isin(sectors).to_numpy()
    prodm = (sc.cov[eid]
             & ei["entity_from"].eq("Process").to_numpy()
             & ei["entity_to"].eq("Flow").to_numpy()
             & ei["valuation"].eq(acc.valuation_roles.content).to_numpy())

    legs = ei[bilat].copy()
    # priced with the EXPORTER's concentration — the grade belongs to the origin
    legs["cc"] = f[legs["edge_id"].to_numpy()] \
        * conc_for(conc_lookup, legs["sector_from"], legs["region_from"])
    exp_cc = legs.groupby(["sector_from", "region_from", "time"])["cc"].sum()
    imp_cc = legs.groupby(["sector_from", "region_to", "time"])["cc"].sum()
    imp_cc.index.names = exp_cc.index.names

    prod = ei[prodm].copy()
    prod["cc"] = f[prod["edge_id"].to_numpy()]
    prod_cc = prod.groupby(["sector_to", "region_to", "time"])["cc"].sum()
    prod_cc.index.names = exp_cc.index.names

    both = pd.concat([exp_cc.rename("exports_cc"), prod_cc.rename("prod_cc"),
                      imp_cc.rename("import_cc")], axis=1).fillna(0.0)
    both["ref_cc"] = both["prod_cc"] + both["import_cc"]
    both = both[(both["prod_cc"] > 0) & (both["exports_cc"] > 0)]
    both["ratio"] = both["exports_cc"] / both["ref_cc"]
    flagged = both[both["ratio"] > k].reset_index()

    n_edges = 0
    for _, g in flagged.iterrows():
        m = bilat \
            & ei["sector_from"].eq(g["sector_from"]).to_numpy() \
            & ei["region_from"].eq(g["region_from"]).to_numpy() \
            & ei["time"].eq(g["time"]).to_numpy()
        ids = eid[m]
        ids = ids[np.abs(f[ids]) > 0]      # a genuine 0 keeps its σ (no 0-pin)
        sc.set_sigma(ids, cv * np.abs(f[ids]))
        n_edges += len(ids)

    if len(flagged):
        logger.warning(
            "B  outlier-leg screen: %d exporter-sector-years flagged "
            "(implied CC exports > %.1f× covered production+imports) — σ "
            "inflated to cv=%.1f on %d bilateral Mass legs\n%s",
            len(flagged), k, cv, n_edges,
            flagged.sort_values("ratio", ascending=False).head(10).to_string(index=False))
    else:
        logger.info("B  outlier-leg screen: no exporter-sector-year exceeds "
                    "%.1f× covered production+imports — nothing inflated",
                    k)
    return flagged


def screen_contradicted_nodes(sc, logger, *, sectors: tuple, cv):
    """σ-inflate the outflow edges of the contradicted Flow nodes (ADR 0019).

    The outflow edges of the nodes of ``sectors`` go to ``cv·|f|`` (``cv=None``
    detects only). The closure threshold is ``flow_node_balance.K_CLOSE``, shared
    with Stage 3's anchors so both apply one rule.

    Detection lives in ``pysuto.flow_node_balance`` so Stage 3 applies the
    identical rule to the scale-total anchors.

    Runs **after** imputation: the inflow side of a Flow node (its Process→Flow
    product leg) is never fed, so pre-cascade its prior is 0 and no node looks
    contradicted.

    Parameters
    ----------
    sc : ScreenContext
        The context; ``sc.set_sigma`` receives the inflated σ.
    logger : logging.Logger
        Receives the log lines.
    sectors : tuple of str
        The flow sectors to judge.
    cv : float or None
        The relative σ of an inflated edge; ``None`` detects only.

    Returns
    -------
    pandas.DataFrame
        The report of the failing nodes only; an empty frame if none.
    """
    keys, report = contradicted_flow_nodes(
        sc.acc, sc.agg_result, sectors=sectors, ei=sc.ei)
    if not keys:
        logger.info("B  contradicted-node screen: every %s node's outflow "
                    "prior honours its inflow — nothing inflated",
                    "/".join(sectors))
        return report

    ei, eid, f = sc.ei, sc.eid, sc.f
    outflow = sc.cov[eid] & ei["entity_from"].eq("Flow").to_numpy()
    node_key = list(zip(ei["sector_from"], ei["region_from"], ei["time"]))
    hit = outflow & np.array([k in keys for k in node_key])

    ids = eid[hit]
    ids = ids[np.abs(f[ids]) > 0]          # a genuine 0 keeps its σ (no 0-pin)
    if cv is not None:
        sc.set_sigma(ids, cv * np.abs(f[ids]))
    logger.warning(
        "B  contradicted-node screen: %d %s node-years whose outflow prior is "
        "< %.2f× their inflow prior (%d outflow edges) — σ action: %s\n%s",
        len(keys), "/".join(sectors), K_CLOSE, len(ids),
        f"cv={cv}" if cv is not None
        else "none (ADR 0019 — detector only)",
        report.head(10).to_string(index=False))
    return report
