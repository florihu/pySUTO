"""
toy_world.py
============
The **toy world** of the tutorial: the generator the toy case is a stand-in for. A small
synthetic case of the fictional metal **orium**, generated from a planted, perfectly
balanced **ground truth** and observed through three **synthetic feeds**; the case
declaration and its runner are in :mod:`pysuto.tutorial.toy`, the scoring against the
truth and the exercise hooks in :mod:`pysuto.tutorial.toy_score`. A case of your own
replaces this module with its own acc spec, params and feeds.

The world
---------
Three regions over the years ``"2001"``–``"2005"``, a gross-mass and an orium-content
valuation, and no ``ROW``: the world is closed.

* **Montara** mines about 1,000 kt of ore a year at about 1 % grade, mills it and exports
  most of the concentrate; its smelter is small.
* **Portua** is the port: smelters that run on imported concentrate and scrap, and no
  mines, a structural zero.
* **Isla** is self-sufficient and modest in everything.

Thirteen sectors (``ACC_SPEC``): ``Deposit → Mining → Ore → Milling → Concentrate →
Smelting → Metal → {Use, Stock}``, with ``WasteRock`` (a satellite of Mining, outside its
mass balance), ``Tailings``, ``Slag`` and ``Scrap`` as system-boundary nodes.
Concentrate is the one tradable product and ``Metal → Stock`` the one signed leg: 42
edges per year and valuation, 420 in all.

Constants
---------
``FEED_IDS`` — the three feeds. ``BUREAU_GAPS`` — the (region, year) pairs the Bureau did
not publish; ``BUREAU_UNIT`` — its content unit. ``CUSTOMS_CODE`` — the Customs feed's
partner code of each region. ``EDGE_KEY`` — the truth's columns that name an edge.
``ENTITY`` — the entity (``Process``, ``Flow``, …) of each sector.

The sources
-----------
Three synthetic feeds report on the truth, each in its own vocabulary and each noisy at
exactly the coefficient of variation its pedigree implies (Laner et al. 2016, as Stage 1
computes it). The **Survey** reports ore extraction in gross mass, one row per mining
region-year. The **Bureau** reports the chain in orium content (mine, concentrate and
refined output, scrap feed, consumption and the signed stock change), with primary and
secondary refined output as two series that one root edge pools, and two region-years it
did not publish. The Bureau also publishes Isla's ore extraction in gross mass, all five
years, a table apart from its content chain: the one edge the Survey covers too, where
Stage 2's aggregation weighs two observations (``_OVERLAP_REGION``). The **Customs**
feed reports the bilateral concentrate legs in gross mass, under partner codes rather
than region names. One of the three carries one deliberate error; :func:`reveal` names
it.

One fixed seed: this module is ``src/``'s exception to "no RNG" (CLAUDE.md); the
truth's year-to-year wiggle and the feeds' noise come from ``np.random.default_rng``.
Stage 1 records the seed in every feed run's sidecar.

Public API
----------
``ACC_SPEC``, ``ACC_REF``, :func:`build_acc` — the accounting structure (the acc
spec) and its default build record; ``GROSS``, ``CONTENT``, ``RAW``, ``SEC``,
``DEMAND``, ``UNITS`` — its labels; ``SEED``, ``ACC_ID``, ``ACC_ID_COPRODUCT``,
``REGIONS``, ``YEARS``, ``FEED_IDS``.
:func:`truth` — the ground truth, :func:`world_totals` — its world-level sums (all that
chapter 00 shows), :func:`truth_vector` — it as an edge vector; :func:`make_feeds` — the
three synthetic feeds, :func:`reveal` — the planted defect, :func:`planted_edge_id`;
``BUREAU_GAPS``, ``BUREAU_UNIT``, ``CUSTOMS_CODE``, ``EDGE_KEY`` — the feeds' constants.
:func:`write_params` — the ``conc``, ``eff`` and ``stripping_ratio`` CSVs;
:func:`write_inputs` — the input registries of a run tree; :func:`run_tree`,
:func:`load_acc`, :func:`edge_id` — the tree's directories, its acc and an edge's id.
:func:`run_stage1` — Stage 1: the inputs, the acc and the three synthetic feeds.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from pysuto import acc_store
from pysuto.acc import AccountingStructure
from pysuto.acc_store import write_build_record
from pysuto.conc import ConcordanceTable
from pysuto.feedpipe import (
    build_F_src,
    log_concordance_start,
    log_concordance_summary,
    propagate_with_row_penalty,
    register_feed,
    step_C_build_weight_matrix,
)
from pysuto.input_registry import InputRegistries
from pysuto.logging import get_logger
from pysuto.meta import DataFeedMetadata
from pysuto.registry import (
    DataFeedRegistry,
    stage_timer,
)

_log = get_logger("pysuto.tutorial.toy_world")

PathLike = Union[str, os.PathLike]


# =============================================================================
# The accounting structure
# =============================================================================

SEED    = 59
ACC_ID  = "toy"
ACC_ID_COPRODUCT = "toy_coproduct"      # the co-product variant's acc id (#130)
ACC_ID_NOMINE    = "toy_nomine"         # the variant without Portua's mine chain
REGIONS = ("Montara", "Portua", "Isla")
YEARS   = ("2001", "2002", "2003", "2004", "2005")

# The toy's own labels, defined once; the roles they are bound to are in ACC_SPEC (ADR 0034).
GROSS   = "Gross"     # the gross-mass valuation
CONTENT = "Content"   # the orium-content valuation
RAW     = "Raw"       # boundary sub of extraction (Deposit)
SEC     = "Sec"       # boundary sub of secondary inputs and residual outputs
DEMAND  = "Demand"    # boundary sub of final demand
# The bureau feed Supply_Use column: each value mapped to the endpoint its rows classify.
AUX_SIDES = {"Supply": "from", "Use": "to"}
#: The unit label of each valuation: ``kt`` for gross mass, ``kt Content`` for content.
UNITS   = {GROSS: "kt", CONTENT: f"kt {CONTENT}"}    # "kt" vs "kt Content" in every report

#: The toy's accounting structure as a spec: sectors, supply, use and valuations.
ACC_SPEC: dict = {
    "sectors": [
        {"name": "Deposit",     "entity": "SB",      "sub": RAW, "role": "nature"},
        {"name": "Mining",      "entity": "Process"},
        {"name": "Ore",         "entity": "Flow"},
        {"name": "WasteRock",   "entity": "SB",      "sub": SEC, "role": "secondary"},
        {"name": "Milling",     "entity": "Process"},
        {"name": "Concentrate", "entity": "Flow"},
        {"name": "Tailings",    "entity": "SB",      "sub": SEC, "role": "secondary"},
        {"name": "Smelting",    "entity": "Process"},
        {"name": "Scrap",       "entity": "SB",      "sub": SEC, "role": "secondary"},
        {"name": "Metal",       "entity": "Flow"},
        {"name": "Slag",        "entity": "SB",      "sub": SEC, "role": "secondary"},
        {"name": "Use",         "entity": "SB",      "sub": DEMAND, "role": "final_demand"},
        {"name": "Stock",       "entity": "SB",      "sub": DEMAND, "role": "final_demand"},
    ],
    "regions":    list(REGIONS),
    "valuations": [{"name": GROSS,   "role": "gross"},
                   {"name": CONTENT, "role": "content"}],
    "times":      list(YEARS),
    "supply":     {"Mining":   ["Ore", "WasteRock"],
                   "Milling":  ["Concentrate", "Tailings"],
                   "Smelting": ["Metal", "Slag"]},
    "use":        {"Deposit":     ["Mining"],
                   "Ore":         ["Milling"],
                   "Concentrate": ["Smelting"],
                   "Scrap":       ["Smelting"],
                   "Metal":       ["Use", "Stock"]},
    "tradable":   ["Concentrate"],
    "accounting": [
        {"from": "Process", "to": "Flow",    "same_region": True},
        {"from": "Process", "to": "SB",      "same_region": True},
        {"from": "Flow",    "to": "Process", "same_region": False},
        {"from": "Flow",    "to": "SB",      "same_region": False},
        {"from": "SB",      "to": "Process", "same_region": True},
    ],
    # the signed stock-change leg; every other edge keeps the default [0, 1e9]
    "bounds": [
        {"Sector_from": "Metal", "Region_from": "*", "Sector_to": "Stock",
         "Region_to": "*", "Time": "*", "Valuation": "*",
         "Lower": "-1000000", "Upper": "1000000"},
    ],
    # waste rock is a satellite mass flow outside the Mining balance (ADR 0038)
    "masks": [
        {"mask_name": "massbal_scope", "logic": "include",
         "sector_from": "*",      "sector_to": "*"},
        {"mask_name": "massbal_scope", "logic": "exclude",
         "sector_from": "Mining", "sector_to": "WasteRock"},
    ],
}

# The ref :func:`build_acc` records when it is given no input-registry entry (a run tree
# built by :func:`run_stage1` records the registry's entry instead, #124). ``code`` is a
# hash of ACC_SPEC.
#: The toy's default acc build record, an acc input entry.
ACC_REF = {"id": ACC_ID, "version": 1,
           "code": hashlib.sha256(json.dumps(ACC_SPEC, sort_keys=True).encode()
                                  ).hexdigest()[:8]}


#: The nodes of Portua that the no-mine variant leaves out: the mine chain, from the
#: deposit to the concentrate that a mill would supply. Portua has no mine, a structural zero.
NOMINE_ABSENT = [{"sector": sector, "region": "Portua"} for sector in
                 ("Deposit", "Mining", "Ore", "WasteRock", "Milling", "Tailings",
                  "Concentrate")]


def acc_spec(coproduct: bool = False, nomine: bool = False) -> dict:
    """Return the toy's acc spec.

    With ``coproduct`` Smelting also supplies ``Dust``, a second Flow product that a
    ``Use`` edge consumes. With ``nomine`` Portua lacks its mine chain
    (``NOMINE_ABSENT``): the system definition has no process there to hold a ghost flow.
    The default is ``ACC_SPEC``.

    Parameters
    ----------
    coproduct : bool, default ``False``
        Build the co-product variant.
    nomine : bool, default ``False``
        Build the variant without Portua's mine chain.

    Returns
    -------
    dict
        The acc spec.
    """
    _acc_id(coproduct, nomine)
    if not (coproduct or nomine):
        return ACC_SPEC
    spec = copy.deepcopy(ACC_SPEC)
    if coproduct:
        spec["sectors"].insert(10, {"name": "Dust", "entity": "Flow"})
        spec["supply"]["Smelting"] = ["Metal", "Dust", "Slag"]
        spec["use"]["Dust"] = ["Use"]
    if nomine:
        spec["absent"] = copy.deepcopy(NOMINE_ABSENT)
    return spec


def _acc_id(coproduct: bool = False, nomine: bool = False) -> str:
    """The acc id of a variant of the toy; the one place that refuses the two together."""
    if coproduct and nomine:
        raise ValueError("the co-product and no-mine variants do not combine")
    return ACC_ID_COPRODUCT if coproduct else ACC_ID_NOMINE if nomine else ACC_ID


def build_acc(storage_dir: PathLike, ref: Optional[dict] = None,
              coproduct: bool = False, nomine: bool = False) -> AccountingStructure:
    """Build the toy's accounting structure and save it.

    The structure is built from ``ACC_SPEC`` (``acc_spec(coproduct)``) and saved under
    ``storage_dir/toy`` (``toy_coproduct``, ``toy_nomine``) with its build record.

    Parameters
    ----------
    storage_dir : str or path-like
        The acc store.
    ref : dict, optional
        The acc input entry of the build record; ``ACC_REF`` when ``None``.
    coproduct : bool, default ``False``
        Build the co-product variant.
    nomine : bool, default ``False``
        Build the variant without Portua's mine chain.

    Returns
    -------
    AccountingStructure
        The structure: 420 admissible edges, 480 with the co-product, 330 without
        Portua's mine chain.
    """
    acc = AccountingStructure.from_spec(acc_spec(coproduct, nomine),
                                        _acc_id(coproduct, nomine),
                                        storage_dir=str(storage_dir))
    acc_store.save(acc)
    write_build_record(str(storage_dir), ref or dict(ACC_REF, id=acc.id))
    return acc


# =============================================================================
# The ground truth (numbers are the spec author's call, #59)
# =============================================================================

_ORE_KT    = {"Montara": (1000.0, 25.0), "Isla": (400.0, 10.0)}  # kt ore in 2003, kt/yr
_GRADE     = {"Montara": 0.010, "Isla": 0.008}                  # ore grade, kt Content per kt
_EFF_MILL  = 0.90                                               # milling recovery
_EFF_SMELT = 0.97                                               # smelting recovery
_C_CONC    = 0.28                                               # concentrate grade
_C_METAL   = 0.99                                               # metal grade
_C_SCRAP   = 0.70                                               # scrap grade
_C_DUST    = 0.20                                               # dust grade (co-product)
_DUST_SHARE = 0.25                                             # dust's share of products
_K_STRIP   = 2.0                                                # waste rock per ore
# where each region's concentrate goes (shares of its output; Portua mills nothing)
_SHARES    = {"Montara": {"Montara": 0.20, "Portua": 0.70, "Isla": 0.10},
              "Isla":    {"Isla": 0.85, "Portua": 0.15}}
_SCRAP_KT  = {"Montara": (0.5, 0.02), "Portua": (3.0, 0.10), "Isla": (0.8, 0.03)}
# the signed leg: linear in time, crossing zero in every region (kt Content)
_STOCK_KT  = {"Montara": (0.05, -0.15), "Portua": (0.10, -0.40), "Isla": (-0.05, 0.10)}
_WIGGLE    = 0.01      # relative year-to-year noise on ore and scrap (the truth's draw)

_TRUTH_COLUMNS = ["time", "valuation", "from_region", "from_sector", "from_entity",
                  "to_region", "to_sector", "to_entity", "value"]
EDGE_KEY       = ["time", "valuation", "from_sector", "from_region", "to_sector",
                  "to_region"]
#: The entity kind (``Process``, ``Flow`` or ``SB``) of each sector.
ENTITY         = {s["name"]: s["entity"] for s in acc_spec(True)["sectors"]}


def truth(seed: int = SEED, coproduct: bool = False) -> pd.DataFrame:
    """The ground truth: every edge's value in both valuations and every year.

    Ore and scrap follow a linear trend with a 1 % seeded wiggle; everything else follows
    from the nominal parameters of :func:`write_params` (grades, recoveries, the
    stripping ratio, the concentrate shares), so every ``Process`` and ``Flow`` node
    balances in both valuations, waste rock excluded from Mining's balance (ADR 0038).

    Parameters
    ----------
    seed : int, default ``SEED``
        The seed of the year-to-year wiggle.
    coproduct : bool, default ``False``
        Build the co-product variant.

    Returns
    -------
    pandas.DataFrame
        420 rows (480 with ``coproduct``), columns ``time, valuation, from_region,
        from_sector, from_entity, to_region, to_sector, to_entity, value`` (in ``UNITS``
        of the valuation).

    Notes
    -----
    ``coproduct`` adds ``Dust`` to Smelting's products: the pooled recovery
    ``Σ products = eff · Σ inputs`` stays ``_EFF_SMELT``, and ``_DUST_SHARE`` of the
    product content leaves as dust at grade ``_C_DUST``, the rest as metal. The draws
    are the same, so the other edges are those of the toy.
    """
    rng  = np.random.default_rng([seed, 0])
    rows = []

    def edge(t, fs, fr, ts, tr, mass, cc):
        for valuation, value in ((GROSS, mass), (CONTENT, cc)):
            rows.append((t, valuation, fr, fs, ENTITY[fs], tr, ts, ENTITY[ts],
                         float(value)))

    for t in YEARS:
        c     = int(t) - 2003
        ore   = {r: 0.0 for r in REGIONS}
        scrap = {}
        for r in REGIONS:
            if r in _ORE_KT:
                lvl, slope = _ORE_KT[r]
                ore[r] = (lvl + slope * c) * (1.0 + _WIGGLE * rng.standard_normal())
            lvl, slope = _SCRAP_KT[r]
            scrap[r] = (lvl + slope * c) * (1.0 + _WIGGLE * rng.standard_normal())

        conc_cc = {}
        for r in REGIONS:
            m, g = ore[r], _GRADE.get(r, 0.0)
            conc_cc[r] = _EFF_MILL * g * m
            conc_mass  = conc_cc[r] / _C_CONC
            edge(t, "Deposit",  r, "Mining",      r, m,             g * m)
            edge(t, "Mining",   r, "Ore",         r, m,             g * m)
            edge(t, "Mining",   r, "WasteRock",   r, _K_STRIP * m,  0.0)
            edge(t, "Ore",      r, "Milling",     r, m,             g * m)
            edge(t, "Milling",  r, "Concentrate", r, conc_mass,     conc_cc[r])
            edge(t, "Milling",  r, "Tailings",    r, m - conc_mass, g * m - conc_cc[r])

        for s in REGIONS:
            in_cc, in_mass = 0.0, 0.0
            for r in REGIONS:
                leg = _SHARES.get(r, {}).get(s, 0.0) * conc_cc[r]
                edge(t, "Concentrate", r, "Smelting", s, leg / _C_CONC, leg)
                in_cc   += leg
                in_mass += leg / _C_CONC
            edge(t, "Scrap", s, "Smelting", s, scrap[s] / _C_SCRAP, scrap[s])
            in_cc      += scrap[s]
            in_mass    += scrap[s] / _C_SCRAP
            metal_cc    = _EFF_SMELT * in_cc
            if coproduct:
                dust_cc   = _DUST_SHARE * metal_cc      # the pooled product content
                metal_cc  = metal_cc - dust_cc
                dust_mass = dust_cc / _C_DUST
            metal_mass  = metal_cc / _C_METAL
            lvl, slope  = _STOCK_KT[s]
            stock       = lvl + slope * c
            edge(t, "Smelting", s, "Metal", s, metal_mass,           metal_cc)
            if coproduct:
                edge(t, "Smelting", s, "Dust", s, dust_mass, dust_cc)
                edge(t, "Dust",     s, "Use",  s, dust_mass, dust_cc)
                edge(t, "Smelting", s, "Slag", s, in_mass - metal_mass - dust_mass,
                     in_cc - metal_cc - dust_cc)
            else:
                edge(t, "Smelting", s, "Slag", s, in_mass - metal_mass,
                     in_cc - metal_cc)
            edge(t, "Metal",    s, "Stock", s, stock / _C_METAL,     stock)
            edge(t, "Metal",    s, "Use",   s, metal_mass - stock / _C_METAL,
                 metal_cc - stock)

    return pd.DataFrame(rows, columns=_TRUTH_COLUMNS)


def world_totals(ground_truth: Optional[pd.DataFrame] = None,
                 coproduct: bool = False) -> pd.DataFrame:
    """The ground truth at world level: every flow summed over the three regions.

    The tutorial's chapter 00 shows the truth only through this frame, so no region's
    numbers leak before :func:`reveal` (chapter 07).

    Parameters
    ----------
    ground_truth : pandas.DataFrame, optional
        A frame like :func:`truth`'s; default ``truth(coproduct=coproduct)``.
    coproduct : bool, default ``False``
        Which truth to build when ``ground_truth`` is not given.

    Returns
    -------
    pandas.DataFrame
        One row per ``(time, valuation, from_sector, to_sector)``, columns ``time,
        valuation, from_sector, to_sector, unit, value`` (``unit`` from ``UNITS``).
    """
    frame = truth(coproduct=coproduct) if ground_truth is None else ground_truth
    keys  = ["time", "valuation", "from_sector", "to_sector"]
    world = frame.groupby(keys, sort=False)["value"].sum().reset_index()
    world.insert(4, "unit", world["valuation"].map(UNITS))
    return world


def truth_vector(frame: pd.DataFrame, acc: AccountingStructure) -> np.ndarray:
    """Return ``frame``'s ``value`` column on the structure's edge ids.

    ``frame`` has the edge-key columns of :func:`truth`; every edge of ``acc`` must
    appear exactly once, else ``ValueError``.

    Parameters
    ----------
    frame : pandas.DataFrame
        A frame like :func:`truth`'s.
    acc : AccountingStructure
        The structure whose edge ids index the result.

    Returns
    -------
    numpy.ndarray
        The values, length ``acc.n_edges``.
    """
    merged = acc.edge_meta[["edge_id"] + EDGE_KEY].merge(
        frame[EDGE_KEY + ["value"]], on=EDGE_KEY, how="left")
    if len(merged) != acc.n_edges or merged["value"].isna().any():
        raise ValueError(
            f"truth_vector: {int(merged['value'].isna().sum())} of {acc.n_edges} edges "
            f"have no value, or an edge appears twice ({len(merged)} rows)")
    out = np.empty(acc.n_edges, dtype=float)
    out[merged["edge_id"].to_numpy(dtype=np.int64)] = merged["value"].to_numpy(float)
    return out


# =============================================================================
# The three synthetic feeds
# =============================================================================

FEED_IDS = ("survey", "bureau", "customs")

# reliability, completeness, temporal, geographical, other correlation (Laner et al. 2016)
_PEDIGREE = {"survey":  (2, 3, 2, 2, 2),
             "bureau":  (2, 1, 1, 1, 1),
             "customs": (3, 2, 1, 1, 2)}
_MINING_REGIONS = ("Montara", "Isla")
BUREAU_GAPS     = (("Isla", "2003"), ("Montara", "2004"))   # region-years not published
BUREAU_UNIT     = "kt orium"                                # the Bureau's content unit
_BUREAU_GROSS   = "kt"                                      # ... and its gross-mass unit
# The Bureau's ore tonnage meets the Survey's here, all five years. Isla, not Montara:
# with the Lp rule at p = 1.3 the pooled σ is below both inputs in every year.
_OVERLAP_REGION = "Isla"
CUSTOMS_CODE    = {"Montara": "101", "Portua": "202", "Isla": "303"}

# ── Private: the planted defect (Q27 b: named only by reveal()) ───────────────
_PLANTED = {
    "feed":        "customs",
    "from_sector": "Concentrate",
    "from_region": "Montara",
    "to_sector":   "Smelting",
    "to_region":   "Portua",
    "time":        "2003",
    "valuation":   GROSS,
    "factor":      1000.0,
    "story":       "a gross mass booked in t where the feed reports kt: "
                   "the leg arrives ×1000 (the PNG case of ADR 0033 is kg read as t, "
                   "the same factor)",
}
_PLANTED_EDGE = ("from_sector", "from_region", "to_sector", "to_region", "time",
                 "valuation")


def reveal() -> dict:
    """Return the planted defect: which feed, which edge, by what factor, and the story.

    Returns
    -------
    dict
        The defect's description.
    """
    return dict(_PLANTED)


def planted_edge_id(acc: AccountingStructure) -> int:
    """Return the edge id of the planted defect's leg in ``acc``.

    Parameters
    ----------
    acc : AccountingStructure
        The toy's structure.

    Returns
    -------
    int
        The edge id.
    """
    return edge_id(acc, *(_PLANTED[k] for k in _PLANTED_EDGE))


@dataclass
class SyntheticFeed:
    """A datafeed derived from the ground truth (GLOSSARY.md "Synthetic feed").

    Parameters
    ----------
    feed_id : str
        ``"survey"``, ``"bureau"`` or ``"customs"``.
    raw : pandas.DataFrame
        The feed's rows in its own vocabulary.
    maps : dict
        The five concordance maps.
    metadata : DataFeedMetadata
        The pedigree scores.
    aux_col : str, optional
        The raw column that tells supply rows from use rows.

    Attributes
    ----------
    feed_id : str
        ``"survey"``, ``"bureau"`` or ``"customs"``.
    raw : pandas.DataFrame
        The feed's rows in its own vocabulary: ``Value``, ``Year``, ``Process``,
        ``Region`` and whatever else the feed needs (``FeedDiagnostics`` draws it).
    maps : dict
        The five concordance maps, keyed as ``ConcordanceTable.from_raw`` names them
        (``sector_map_df``, ``region_map_df``, ``time_map_df``, ``valuation_map_df``,
        ``var_map_df``).
    metadata : DataFeedMetadata
        The pedigree scores, as an Excel sidecar would declare them.
    aux_col : str or None
        The raw column that tells supply rows from use rows, where the feed has both.
    """
    feed_id:  str
    raw:      pd.DataFrame
    maps:     dict
    metadata: DataFeedMetadata
    aux_col:  Optional[str] = None


def feed_metadata(feed_id: str) -> DataFeedMetadata:
    """The pedigree metadata of a synthetic feed.

    Parameters
    ----------
    feed_id : str
        ``"survey"``, ``"bureau"`` or ``"customs"``.

    Returns
    -------
    DataFeedMetadata
        The feed's five pedigree scores (``_PEDIGREE``); its total cv is the noise the
        feed is drawn at.
    """
    rel, comp, temp, geo, oth = _PEDIGREE[feed_id]
    return DataFeedMetadata(
        feed_name                = feed_id,
        iedc_type                = "1_F_",
        reliability              = rel,
        completeness             = comp,
        temporal_correlation     = temp,
        geographical_correlation = geo,
        other_correlation        = oth,
        version                  = 0,
        person                   = "pysuto.tutorial.toy",
        dataset_link             = "synthetic (pysuto.tutorial.toy.make_feeds)",
    )


def concordance_maps(sectors: dict, regions: dict, units: dict, variables: list,
                     aux_col: Optional[str] = None) -> dict:
    """The five concordance maps of a synthetic feed, in the keywords
    :meth:`~pysuto.conc.ConcordanceTable.from_raw` takes.

    Parameters
    ----------
    sectors, regions, units : dict
        The feed's sector, region and unit labels, each mapped to the root's.
    variables : list of tuple
        ``(raw column, src column)`` pairs of the variable map.
    aux_col : str, optional
        The extra variable-map column of a feed with a Supply/Use column.

    Returns
    -------
    dict
        ``sector_map_df``, ``region_map_df``, ``time_map_df`` (the years, unchanged),
        ``valuation_map_df`` and ``var_map_df``.
    """
    var_columns = ["raw_var", "src_var"] + ([aux_col] if aux_col else [])
    return {
        "sector_map_df":    pd.DataFrame(sorted(sectors.items()),
                                         columns=["src_sector", "root_sector"]),
        "region_map_df":    pd.DataFrame(sorted(regions.items()),
                                         columns=["src_region", "root_region"]),
        "time_map_df":      pd.DataFrame({"src_time":  list(YEARS),
                                          "root_time": list(YEARS)}),
        "valuation_map_df": pd.DataFrame(sorted(units.items()),
                                         columns=["src_valuation", "root_valuation"]),
        "var_map_df":       pd.DataFrame(variables, columns=var_columns),
    }


def _noisy(values: np.ndarray, cv: float, rng: np.random.Generator,
           keep: np.ndarray) -> np.ndarray:
    """``values · (1 + cv·ε)`` with ε drawn N(0, 1) and rescaled so that its RMS over the
    ``keep`` rows is exactly 1: the feed's empirical CV against the truth is its
    pedigree CV, not a draw near it."""
    eps = rng.standard_normal(values.size)
    eps = eps / np.sqrt(np.mean(eps[keep] ** 2))
    return values * (1.0 + cv * eps)


def _finish(feed_id: str, frame: pd.DataFrame, rng: np.random.Generator,
            planted: Optional[np.ndarray] = None,
            planted_factor: Optional[float] = None) -> pd.DataFrame:
    """Replace the ``_truth`` column by the noisy ``Value``; multiply planted rows by
    ``planted_factor`` (default: the planted defect's)."""
    cv      = feed_metadata(feed_id).to_pedigree_scores().total_cv()
    planted = np.zeros(len(frame), dtype=bool) if planted is None else planted
    value   = _noisy(frame["_truth"].to_numpy(dtype=float), cv, rng, ~planted)
    value[planted] *= _PLANTED["factor"] if planted_factor is None else planted_factor
    return (frame.drop(columns="_truth").assign(Value=value)
                 .reset_index(drop=True))


def make_feeds(ground_truth: pd.DataFrame, seed: int = SEED,
               planted_factor: Optional[float] = None) -> "dict[str, SyntheticFeed]":
    """Derive the three synthetic feeds from the ground truth.

    The feeds are reclassified into each feed's vocabulary, noisy at exactly the
    pedigree CV, with the Bureau's two unpublished region-years left out and one
    deliberate error planted.

    Parameters
    ----------
    ground_truth : pandas.DataFrame
        A frame like :func:`truth`'s.
    seed : int, default ``SEED``
        The seed of the noise.
    planted_factor : float, optional
        Replaces the error's factor; ``1.0`` plants none.

    Returns
    -------
    dict
        ``{"survey": SyntheticFeed, "bureau": ..., "customs": ...}``.
    """
    rng = np.random.default_rng([seed, 1])
    tv  = ground_truth.set_index(EDGE_KEY)["value"]

    def val(t, v, fs, fr, ts, tr) -> float:
        return float(tv.loc[(t, v, fs, fr, ts, tr)])

    # ── Survey: ore extraction (Deposit → Mining), gross mass, 1:1 ───────
    survey = pd.DataFrame(
        [(t, r, "extraction", "crude ore", "kt",
          val(t, GROSS, "Deposit", r, "Mining", r))
         for t in YEARS for r in _MINING_REGIONS],
        columns=["Year", "Region", "Process", "Material", "Unit", "_truth"])
    feeds = {"survey": SyntheticFeed(
        feed_id  = "survey",
        raw      = _finish("survey", survey, rng),
        maps     = concordance_maps({"crude ore": "Deposit"}, {r: r for r in REGIONS},
                                    {"kt": GROSS},
                                    [("Year",     "src_time"),
                                     ("Material", "src_sector_from"),
                                     ("Region",   "src_region_from"),
                                     ("Region",   "src_region_to"),
                                     ("Unit",     "src_valuation")]),
        metadata = feed_metadata("survey"),
    )}

    # ── Bureau: the chain in content, two refined series, two gaps ───────
    rows = []
    for t in YEARS:
        for r in REGIONS:
            if (r, t) in BUREAU_GAPS:
                continue
            if r in _MINING_REGIONS:
                rows.append((t, r, "Supply", "mine", "ore",
                             val(t, CONTENT, "Mining", r, "Ore", r)))
                rows.append((t, r, "Supply", "concentrator", "concentrate",
                             val(t, CONTENT, "Milling", r, "Concentrate", r)))
            metal   = val(t, CONTENT, "Smelting", r, "Metal", r)
            scrap   = val(t, CONTENT, "Scrap",    r, "Smelting", r)
            ore_in  = sum(val(t, CONTENT, "Concentrate", q, "Smelting", r)
                          for q in REGIONS)
            primary = metal * ore_in / (ore_in + scrap)
            rows.append((t, r, "Supply", "primary refinery",   "refined", primary))
            rows.append((t, r, "Supply", "secondary refinery", "refined",
                         metal - primary))
            rows.append((t, r, "Use",    "secondary refinery", "scrap",   scrap))
            rows.append((t, r, "Use",    "fabrication",        "refined",
                         val(t, CONTENT, "Metal", r, "Use", r)))
            rows.append((t, r, "Use",    "stocks",             "refined",
                         val(t, CONTENT, "Metal", r, "Stock", r)))
    bureau = pd.DataFrame(rows, columns=["Year", "Region", "Supply_Use", "Process",
                                         "Item", "_truth"]).assign(Unit=BUREAU_UNIT)
    # The one overlap edge: the Bureau also publishes one region's mined ore tonnage in
    # gross mass, Deposit → Mining, the edge the Survey covers. It is its own table, so
    # the unpublished region-years do not apply, and its noise has its own generator
    # (every other draw is unchanged).
    extra = pd.DataFrame(
        [(t, _OVERLAP_REGION, "Supply", "deposit", "mine",
          val(t, GROSS, "Deposit", _OVERLAP_REGION, "Mining", _OVERLAP_REGION))
         for t in YEARS],
        columns=["Year", "Region", "Supply_Use", "Process", "Item", "_truth"]
    ).assign(Unit=_BUREAU_GROSS)
    feeds["bureau"] = SyntheticFeed(
        feed_id  = "bureau",
        raw      = pd.concat([_finish("bureau", bureau, rng),
                              _finish("bureau", extra,
                                      np.random.default_rng([seed, 2]))],
                             ignore_index=True),
        maps     = concordance_maps({"mine": "Mining", "concentrator": "Milling",
                                     "primary refinery": "Smelting",
                                     "secondary refinery": "Smelting",
                                     "fabrication": "Use", "stocks": "Stock",
                                     "ore": "Ore", "concentrate": "Concentrate",
                                     "refined": "Metal", "scrap": "Scrap",
                                     "deposit": "Deposit"},
                                    {r: r for r in REGIONS},
                                    {BUREAU_UNIT: CONTENT, _BUREAU_GROSS: GROSS},
                                    [("Year",    "src_time",        None),
                                     ("Unit",    "src_valuation",   None),
                                     ("Region",  "src_region_from", None),
                                     ("Region",  "src_region_to",   None),
                                     ("Process", "src_sector_from", "Supply"),
                                     ("Item",    "src_sector_to",   "Supply"),
                                     ("Item",    "src_sector_from", "Use"),
                                     ("Process", "src_sector_to",   "Use")],
                                    aux_col="Supply_Use"),
        metadata = feed_metadata("bureau"),
        aux_col  = "Supply_Use",
    )

    # ── Customs: bilateral concentrate legs, gross mass, partner codes ───
    rows = []
    for t in YEARS:
        for r in REGIONS:
            for s in REGIONS:
                leg = val(t, GROSS, "Concentrate", r, "Smelting", s)
                if r != s and leg > 0.0:
                    rows.append((t, "261790", CUSTOMS_CODE[r], CUSTOMS_CODE[s], leg))
    customs = pd.DataFrame(rows, columns=["Year", "Process", "Region", "Partner",
                                          "_truth"]).assign(Unit="kt")
    planted = ((customs["Year"] == _PLANTED["time"])
               & (customs["Region"] == CUSTOMS_CODE[_PLANTED["from_region"]])
               & (customs["Partner"] == CUSTOMS_CODE[_PLANTED["to_region"]])
               ).to_numpy()
    feeds["customs"] = SyntheticFeed(
        feed_id  = "customs",
        raw      = _finish("customs", customs, rng, planted, planted_factor),
        maps     = concordance_maps({"261790": "Concentrate"},
                                    {code: r for r, code in CUSTOMS_CODE.items()},
                                    {"kt": GROSS},
                                    [("Year",    "src_time"),
                                     ("Process", "src_sector_from"),
                                     ("Region",  "src_region_from"),
                                     ("Partner", "src_region_to"),
                                     ("Unit",    "src_valuation")]),
        metadata = feed_metadata("customs"),
    )
    return feeds


# =============================================================================
# The parameters
# =============================================================================

_PARAM_COLUMNS = [
    "param_id", "param_type", "agg", "description",
    "a_sector_from", "a_entity_from", "a_region_from", "a_sector_to", "a_entity_to",
    "a_region_to", "a_time", "a_valuation",
    "b_sector_from", "b_entity_from", "b_region_from", "b_sector_to", "b_entity_to",
    "b_region_to", "b_time", "b_valuation",
    "value_nominal", "unc_type", "value_sd", "value_min", "value_max",
    "pedigree_reliability", "pedigree_completeness", "pedigree_temporal_correlation",
    "pedigree_geographical_correlation", "pedigree_other_correlation",
    "epsilon", "source", "comment",
]
_SOURCE = "pysuto.tutorial.toy: a synthetic case; its ground truth uses this nominal value"

# A concentration row ties an edge's content to its gross mass: "into" rows cover the
# edges into the sector, "out" rows the edges out of it (the template's use and supply).
#    (param_id,                edges,  sector,        region,    value,             sd)
_CONC_ROWS = (
    ("concoreusemontara",     "into", "Ore",         "Montara", _GRADE["Montara"], 1e-3),
    ("concoresupplymontara",  "out",  "Ore",         "Montara", _GRADE["Montara"], 1e-3),
    ("concoreuseisla",        "into", "Ore",         "Isla",    _GRADE["Isla"],    8e-4),
    ("concoresupplyisla",     "out",  "Ore",         "Isla",    _GRADE["Isla"],    8e-4),
    ("concconcentrateuse",    "into", "Concentrate", "*",       _C_CONC,           0.02),
    ("concconcentratesupply", "out",  "Concentrate", "*",       _C_CONC,           0.02),
    ("concmetaluse",          "into", "Metal",       "*",       _C_METAL,          5e-3),
    ("concmetalsupply",       "out",  "Metal",       "*",       _C_METAL,          5e-3),
    ("concscrapsupply",       "out",  "Scrap",       "*",       _C_SCRAP,          0.05),
    ("concslaguse",           "into", "Slag",        "*",       0.015,             3e-3),
    ("conctailingsuse",       "into", "Tailings",    "*",       0.001,             2e-4),
    ("concwasterockuse",      "into", "WasteRock",   "*",       0.0,               0.0),
)

# An efficiency row ties a process's content product to its input; agg=true pools every
# input.
#    (param_id,      agg,    input, process,    product,       value,      min,  max)
_EFF_ROWS = (
    ("effmilling",  "",     "Ore", "Milling",  "Concentrate", _EFF_MILL,  0.85, 0.95),
    ("effsmelting", "true", "*",   "Smelting", "Metal",       _EFF_SMELT, 0.95, 0.99),
)


def _param_row(**fields) -> dict:
    row = dict.fromkeys(_PARAM_COLUMNS, "")
    row.update(source=_SOURCE, **fields)
    return row


def _a_b(a: tuple, b: tuple) -> dict:
    keys = _PARAM_COLUMNS[4:20]
    return dict(zip(keys, a + b))


# The co-product variant (#130): dust's two concentration rows, and the one pooled
# smelting efficiency row, whose B side is every Flow product of Smelting.
_CONC_ROWS_COPRODUCT = (
    ("concdustuse",    "into", "Dust", "*", _C_DUST, 0.02),
    ("concdustsupply", "out",  "Dust", "*", _C_DUST, 0.02),
)


def write_params(params_dir: PathLike, coproduct: bool = False) -> "dict[str, Path]":
    """Write the toy's ``conc``, ``eff`` and ``stripping_ratio`` CSVs.

    The files are ``params_dir/<param_id>/current/params.csv`` in the project's params
    schema (``pysuto/tutorial/params_template.csv``, which ``python -m pysuto tutorial``
    copies out). With ``coproduct`` the Dust concentration rows are added and both
    Smelting products are pooled on the ``effsmelting`` row (product ``*``, the Flow
    outputs of Smelting): Stage 3's agg row is then ``Σ (Metal + Dust) − eff · Σ inputs``.

    Parameters
    ----------
    params_dir : str or path-like
        The params registry's folder.
    coproduct : bool, default ``False``
        Write the co-product variant.

    Returns
    -------
    dict
        ``{param_id: path}``.
    """
    same_content = ("same",) * 7 + (CONTENT,)
    conc = []
    for pid, edges, sector, region, value, sd in (
            _CONC_ROWS + (_CONC_ROWS_COPRODUCT if coproduct else ())):
        entity = ENTITY[sector]
        a = (("*", "*", "*", sector, entity, region, "*", GROSS) if edges == "into"
             else (sector, entity, region, "*", "*", "*", "*", GROSS))
        conc.append(_param_row(
            param_id=pid, param_type="concentration",
            description=f"orium content of {sector} ({entity}) on the edges "
                        f"{'into' if edges == 'into' else 'out of'} it, "
                        f"{'every region' if region == '*' else region}",
            value_nominal=value, unc_type="sd", value_sd=sd,
            **_a_b(a, same_content)))
    eff = []
    for pid, agg, inp, process, product, value, lo, hi in _EFF_ROWS:
        if coproduct and process == "Smelting":
            product = "*"
        entity = "*" if inp == "*" else ENTITY[inp]
        eff.append(_param_row(
            param_id=pid, param_type="efficiency", agg=agg,
            description=f"orium recovery of {process}: {inp} in, {product} out"
                        + (" (pooled inputs, scrap included)" if agg else ""),
            value_nominal=value, unc_type="min_max", value_min=lo, value_max=hi,
            **_a_b((inp, entity, "*", process, "Process", "same", "*", CONTENT),
                   (process, "Process", "same", product, "Flow", "same", "same",
                    "same"))))
    strip = [_param_row(
        param_id="strippingratio", param_type="stripping_ratio",
        description="waste rock per ore mass at Mining, a satellite outside the Mining "
                    "balance (ADR 0038)",
        value_nominal=_K_STRIP, unc_type="min_max", value_min=1.5, value_max=2.5,
        **_a_b(("Mining", "Process", "*", "Ore", "Flow", "same", "*", GROSS),
               ("Mining", "Process", "same", "WasteRock", "SB", "same", "same",
                "same")))]

    out = {}
    for pid, rows in (("conc", conc), ("eff", eff), ("stripping_ratio", strip)):
        path = Path(params_dir) / pid / "current" / "params.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=_PARAM_COLUMNS).to_csv(path, index=False)
        out[pid] = path
    return out



# The run tree is a data dir (``proc/`` and ``input/``): the stage drivers run on it with
# ``--case toy --data-dir <run_root>``.
_PROC = ("acc", "imp", "const", "opt", "uncprop", "psut")


def run_tree(run_root: PathLike) -> "dict[str, Path]":
    """Return the directories of a run tree, creating them.

    Parameters
    ----------
    run_root : str or path-like
        The data dir.

    Returns
    -------
    dict
        ``{name: path}`` for ``acc``, ``imp``, ``const``, ``opt``, ``uncprop``,
        ``psut``, ``feed`` and ``input``.
    """
    root = Path(run_root)
    tree = {k: root / "proc" / k for k in _PROC}
    tree["feed"]  = root / "proc" / "feed" / "registry"
    tree["input"] = root / "input"
    for path in tree.values():
        path.mkdir(parents=True, exist_ok=True)
    return tree

def is_nomine(tree: dict) -> bool:
    """Return whether the run tree holds the variant without Portua's mine chain.

    Parameters
    ----------
    tree : dict
        The run tree (:func:`run_tree`).

    Returns
    -------
    bool
        ``True`` for the no-mine variant.
    """
    return (tree["acc"] / ACC_ID_NOMINE).is_dir()


def is_coproduct(tree: dict) -> bool:
    """Return whether the run tree holds the co-product variant's structure.

    Parameters
    ----------
    tree : dict
        The run tree (:func:`run_tree`).

    Returns
    -------
    bool
        ``True`` for the co-product variant.
    """
    return (tree["acc"] / ACC_ID_COPRODUCT).is_dir()


def load_acc(tree: dict) -> AccountingStructure:
    """Load the accounting structure of a run tree.

    Parameters
    ----------
    tree : dict
        The run tree (:func:`run_tree`).

    Returns
    -------
    AccountingStructure
        The structure of the variant the tree holds, else the core one.
    """
    return acc_store.load(_acc_id(is_coproduct(tree), is_nomine(tree)),
                          storage_dir=str(tree["acc"]))

def write_inputs(run_root: PathLike, coproduct: bool = False,
                 nomine: bool = False) -> InputRegistries:
    """Lay the toy's inputs out as a data dir's input registries under ``run_root/input``.

    The inputs are the acc spec as ``acc/toy/current/acc.json`` (ADR 0046;
    ``acc/toy_coproduct`` with ``coproduct``, ``acc/toy_nomine`` with ``nomine``) and the
    :func:`write_params` CSVs.

    Parameters
    ----------
    run_root : str or path-like
        The data dir.
    coproduct : bool, default ``False``
        Lay out the co-product variant.
    nomine : bool, default ``False``
        Lay out the variant without Portua's mine chain.

    Returns
    -------
    InputRegistries
        The registries, scanned (v1 on a fresh tree).
    """
    input_root = run_tree(run_root)["input"]
    acc_dir = input_root / "acc" / _acc_id(coproduct, nomine) / "current"
    acc_dir.mkdir(parents=True, exist_ok=True)
    (acc_dir / "acc.json").write_text(json.dumps(acc_spec(coproduct, nomine), indent=2),
                                      encoding="utf-8")
    write_params(input_root / "params", coproduct)
    return InputRegistries.initialize(root=str(input_root))


def feed_steps(feed: SyntheticFeed, acc: AccountingStructure, p: float) -> tuple:
    """Stage 1's steps B–D for one synthetic feed: concordance, weight matrix, the
    source vector and the propagated root values, at Lp exponent ``p``. Returns
    ``(ct, wm, F_src, result, row_summary)``.

    ``feedpipe.run_feed`` does not fit: it reads a registered feed's ``values.csv``,
    ``conc.xlsx`` and Excel metadata sidecar from a data dir. The toy's feeds carry their
    raw rows, maps and metadata in memory, so the steps run here directly.
    """
    log_concordance_start(feed.feed_id, feed.raw)
    ct = ConcordanceTable.from_raw(
        feed.raw, acc, **feed.maps, id=feed.feed_id, aux_col=feed.aux_col,
        aux_sides=AUX_SIDES if feed.aux_col else None, allow_unmatched_edges=False)
    log_concordance_summary(ct)
    wm    = step_C_build_weight_matrix(ct)
    F_src = build_F_src(feed.raw, ct, label=feed.feed_id)
    result, row_summary = propagate_with_row_penalty(wm, F_src, feed.metadata, acc,
                                                     p=p)
    return ct, wm, F_src, result, row_summary


def register_synthetic_feed(feed: SyntheticFeed, acc: AccountingStructure, acc_entry,
                             registry: DataFeedRegistry, label: str, seed: int,
                             p: float) -> tuple:
    """Run Stage 1 for one synthetic feed: ``feed_steps``, then register the run.

    Parameters
    ----------
    feed : SyntheticFeed
        The feed to register.
    acc : AccountingStructure
        The toy's structure.
    acc_entry : dict
        The acc input entry the run names as a parent.
    registry : DataFeedRegistry
        The feed registry.
    label : str
        The registry label ``ToyRun.latest`` selects by.
    seed : int
        The seed recorded in the sidecar.
    p : float
        The Lp exponent.

    Returns
    -------
    tuple
        ``(registry entry, cv_src)``.
    """
    _, wm, F_src, result, row_summary = feed_steps(feed, acc, p)
    entry = register_feed(
        wm, feed.metadata, result, registry,
        parents       = {"inputs":   {"acc": dict(acc_entry),
                                      "feed": {"id": feed.feed_id}},
                         "upstream": {}},
        F_src         = F_src,
        label         = label,
        stage_config  = {"p": p, "seed": seed},
        stage_summary = row_summary,
    )
    return entry, result.cv_src


@stage_timer()
def run_stage1(run_root: PathLike, p: float, seed: int = SEED,
               coproduct: bool = False, nomine: bool = False) -> "dict[str, str]":
    """Run Stage 1: lay out the inputs, build the structure, register the feeds.

    The inputs come from :func:`write_inputs`, the accounting structure from the
    registered acc; the three synthetic feeds are registered at Lp exponent ``p``, each
    run's sidecar recording ``seed``. ``coproduct`` is the variant of
    ``pysuto.tutorial.toy_coproduct``; ``nomine`` is the variant without Portua's mine
    chain, whose feeds are those of the core toy.

    Parameters
    ----------
    run_root : str or path-like
        The data dir.
    p : float
        The Lp exponent.
    seed : int, default ``SEED``
        The seed of the truth and the feeds.
    coproduct : bool, default ``False``
        Run the co-product variant.
    nomine : bool, default ``False``
        Run the variant without Portua's mine chain.

    Returns
    -------
    dict
        ``{feed_id: feed_run_id}`` for ``survey``, ``bureau`` and ``customs``.
    """
    tree      = run_tree(run_root)
    acc_id    = _acc_id(coproduct, nomine)
    acc_entry = write_inputs(run_root, coproduct, nomine).acc.entry(acc_id)
    acc       = build_acc(tree["acc"], acc_entry, coproduct, nomine)
    registry  = DataFeedRegistry(odir=str(tree["feed"]))
    registry.load_index()
    run_ids  = {}
    for feed_id, feed in make_feeds(truth(seed, coproduct), seed).items():
        entry, cv_src = register_synthetic_feed(feed, acc, acc_entry, registry,
                                                  feed_id, seed, p)
        run_ids[feed_id] = entry.run_id
        _log.info("stage 1: %s → %s (%d rows, cv %.4f)", feed_id, entry.run_id,
                  len(feed.raw), cv_src)
    return run_ids



def edge_id(acc: AccountingStructure, from_sector: str, from_region: str,
            to_sector: str, to_region: str, time: str, valuation: str) -> int:
    """Return the id of the one edge of ``acc`` with these endpoints, year and valuation.

    Parameters
    ----------
    acc : AccountingStructure
        The structure to search.
    from_sector, from_region, to_sector, to_region : str
        The edge's endpoints.
    time : str
        The year.
    valuation : str
        The valuation.

    Returns
    -------
    int
        ``edge_id``.

    Raises
    ------
    KeyError
        If no edge or more than one matches.
    """
    em  = acc.edge_meta
    hit = em[(em["from_sector"] == from_sector) & (em["from_region"] == from_region)
             & (em["to_sector"] == to_sector) & (em["to_region"] == to_region)
             & (em["time"] == time) & (em["valuation"] == valuation)]
    if len(hit) != 1:
        raise KeyError(f"no single edge {from_sector}[{from_region}] → {to_sector}"
                       f"[{to_region}] {time} {valuation} ({len(hit)} matches)")
    return int(hit["edge_id"].iloc[0])

