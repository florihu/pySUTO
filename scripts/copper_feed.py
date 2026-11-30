"""copper_feed.py
===============
Copper's Stage 1 feed specs: the three feeds as FeedSpecs (``ICSG_FEED``, ``BACI_FEED``,
``CRUDE_ORE_FEED``, #143) with their loaders, and the **complete ICSG FeedSpec**,
``ICSG_SPEC`` (#147): ``ICSG_FEED`` plus the BACI-trade-share weights (ADR 0002 option D;
#53's refusal of stale weights) and the observed-zero hook (#76–#97) with its stamping.
The feed drivers run these specs (``scripts/copper_stage1.py``), whose ``STEPS`` table
holds the Stage-1 build order and whose ``run_stage1`` is copper's Stage-1 hook.

The labels are ``copper_labels``' and the readers of the registered inputs that the
trade builders share are ``copper_inputs``'; this module is the feed side only.

Public API
----------
ICSG_SPEC, BACI_FEED, CRUDE_ORE_FEED              The copper feed specs
ICSG_FEED                                         The loaders' part of ICSG's spec
load_trade_shares                                 The weights, refused when stale (#53)
observed_zero_sigma, icsg_coverage, reported_elsewhere, raw_production,
non_producer_mask, production_zero_mask, stamp_observed_zeros   The observed zeros
"""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import pandas as pd

from copper_inputs import (check_trade_share_parents, icsg_raw_production,
                           icsg_sector_key)
from copper_labels import (AGGREGATES_ID, CRUDE_ORE_ID, LABELS, ORE_GRADE_ID, ROW_REGION,
                           TRADE_SHARES_ID)
from pysuto.conc import ConcordanceTable
from pysuto.feedpipe import FeedSpec, check_file
from feedprep.reexport import MAX_CV_SCALE, icsg_aggregate_members
from feedprep.trade_shares import decoded_edges
from pysuto.input_registry import InputRegistries
from pysuto.logging import get_logger
from pysuto.relation.param_relation import expand_edge_index

_log = get_logger(__name__)

# =============================================================================
# Stage 1 — the feeds (#143)
# =============================================================================
# The three copper feeds as :class:`pysuto.feedpipe.FeedSpec`s, run by
# ``feedpipe.run_feed``. The loaders and hooks moved here unchanged from
# ``scripts/{icsg,baci,crude_ore}_feed.py``. ``ICSG_FEED`` is the loaders' part of ICSG's
# spec: ``ICSG_SPEC`` adds the trade-share weights and the
# observed-zero stamping (#147).

# The Supply_Use column's vocabulary: each value mapped to the endpoint its rows classify.
ICSG_AUX_SIDES  = {"Supply": "from", "Use": "to"}


def _concordance_maps(sheets: dict, sector_cols: list, var_cols: list) -> dict:
    """The five concordance maps of a feed's workbook ``sheets``; ``sector_cols`` and
    ``var_cols`` name the columns of ``sector_map`` and ``variable_map`` it reads."""
    sector_map    = sheets["sector_map"][sector_cols].drop_duplicates()
    region_map    = sheets["region_map"][
        ["src_region", "root_region"]].drop_duplicates()
    time_map      = sheets["time_map"][
        ["src_time", "root_time"]].drop_duplicates()
    valuation_map = sheets["valuation_map"][
        ["src_valuation", "root_valuation"]].drop_duplicates()
    var_map       = sheets["variable_map"][var_cols].copy()

    time_map["src_time"]  = time_map["src_time"].astype(str)
    time_map["root_time"] = time_map["root_time"].astype(str)

    return dict(
        sector_map=sector_map,
        region_map=region_map,
        time_map=time_map,
        valuation_map=valuation_map,
        var_map=var_map,
    )


def load_icsg_raw(path: str) -> pd.DataFrame:
    """The ICSG input's raw rows, ``Year`` as text and ``_sector_key`` (``icsg_sector_key``)
    added: the key ``sector_map`` looks the rows up by."""
    check_file(path, "raw flow data")
    df = pd.read_csv(path)
    df["_sector_key"] = df.apply(
        lambda row: icsg_sector_key(row["Process"], row["Type"], row["Supply_Use"]),
        axis=1)
    df["Year"] = df["Year"].astype(str)
    return df


def load_icsg_tables(path: str) -> dict:
    """The five concordance maps of the ICSG workbook, its ``sector_map`` with the
    ``icsg_type`` and ``supply_use`` columns the fan policy reads."""
    check_file(path, "concordance workbook")
    sheets = pd.read_excel(path, sheet_name=None)
    # icsg_type / supply_use feed the fan-policy leg filter (ADR 0008)
    tables = _concordance_maps(
        sheets, ["src_sector", "root_sector", "icsg_type", "supply_use"],
        ["raw_var", "src_var", "Supply_Use"])
    tables["var_map"]["Supply_Use"] = tables["var_map"]["Supply_Use"].replace("", pd.NA)
    return tables


def icsg_leg_filter(tables: dict) -> dict:
    """Fan policy (ADR 0008): each ICSG Use variable names its input product
    (sector_map icsg_type) — its fan may only land on legs of that supplier
    sector. Without this, the '<any>' open side fans across every incoming
    edge of the consumer node (e.g. Smelting_Scrap value on Concentrate
    legs) and route-keyed trade-share weights bleed across products."""
    sm = tables["sector_map"]
    return dict(
        sm.loc[sm["supply_use"].astype(str).str.lower() == "use",
               ["src_sector", "icsg_type"]].itertuples(index=False, name=None)
    )


def load_baci_raw(path: str) -> pd.DataFrame:
    """The BACI input's raw rows, ``Year`` as text."""
    check_file(path, "raw flow data")
    df = pd.read_csv(path)
    # Year must be str for time_map lookup; Sector stays int for sector_map lookup
    df["Year"] = df["Year"].astype(str)
    return df


def load_crude_ore_raw(path: str) -> pd.DataFrame:
    """The crude-ore input's raw rows, ``Year`` as text."""
    check_file(path, "raw extraction data")
    df = pd.read_csv(path)
    # Year must be str for time_map lookup
    df["Year"] = df["Year"].astype(str)
    return df


def load_plain_tables(path: str) -> dict:
    """The concordance maps of a feed whose ``sector_map`` carries no fan-policy columns
    (BACI, crude ore)."""
    check_file(path, "concordance workbook")
    sheets = pd.read_excel(path, sheet_name=None)
    return _concordance_maps(sheets, ["src_sector", "root_sector"],
                             ["raw_var", "src_var"])


def baci_user_weights(ctx):
    """Load optional user weight table; returns ``(None, {})`` if the file is absent.

    The committed baci weights.csv is the legacy sector-pair format
    (root_sector_from, root_sector_to, weight — e.g. the Cathode→FU/USC/MESC
    100/0/0 to-side fan split; a zero weight leaves a leg uncovered, #40). Since the
    route+time-keyed user_weights seam (commit 8faf5a4) ``ConcordanceTable.from_raw``
    requires the full (sectors, regions, time) key, so a sector-pair row — which by the
    old semantics applied to every route and year — is expanded across all region
    pairs × years here, preserving those semantics.
    """
    weights_file = os.path.join(ctx.feed_dir, "weights.csv")
    if not os.path.isfile(weights_file):
        _log.info("   weights file not found — using equal allocation")
        return None, {}
    wdf = pd.read_csv(weights_file)
    _log.info("   weights file : %s  (%d entries)", weights_file, len(wdf))
    route_cols = {"root_region_from", "root_region_to", "root_time"}
    if route_cols.isdisjoint(wdf.columns):
        acc = ctx.acc
        regions = sorted(acc.node_index["region"].unique())
        times = [str(t) for t in acc.time_range]
        key = pd.MultiIndex.from_product(
            [regions, regions, times],
            names=["root_region_from", "root_region_to", "root_time"],
        ).to_frame(index=False)
        wdf = wdf.merge(key, how="cross")
        _log.info("   weights expanded: legacy sector-pair rows → %d "
                  "full-key rows (all routes × years)", len(wdf))
    return wdf, {}


# ``MAX_CV_SCALE`` (imported from ``feedprep.reexport``) is ADR 0027's cap on the σ
# multiplier; past ~4.8 ADR 0017's damping ceiling (cv 1.0 on a ~0.209 pedigree) makes
# further inflation inert.

# Per-root-edge σ multipliers, applied through the one ``cv_root_scale`` seam
# ADR 0003's ROW penalty already uses. Each file is one root leg per row
# (sector, from-region, to-region, year) and the factor by which that leg's σ
# must grow because part of it is an inference rather than an observation.
CV_SCALE_FILES = {
    "reexport_cv_scale.csv": "ADR 0027 re-attributed legs",
    "quantity_cv_scale.csv": "ADR 0033 reconstructed quantities",
}


def load_cv_scales(acc, feed_dir: str) -> "np.ndarray | None":
    """Combined per-root-edge CV multiplier from every scale file in ``feed_dir``.

    The factors **multiply**: 3,593 of 6,706 Concentrate legs carry an ADR 0027
    re-export scale, and the ADR 0033 reconstruction lands on many of the same
    legs, so assigning would silently undo the netting's σ on every overlap.
    The *product* is capped at ``MAX_CV_SCALE`` rather than each factor, so two
    corrections cannot compound past the point where ADR 0017's damping ceiling
    makes them inert.

    Each factor is applied to **every** cross-region Flow-origin edge of that
    leg in both valuations — for cathode that is the FU/USC/MESC triplet, which
    the feed's own fan splits 100/0/0 (#40).

    Returns ``None`` when no file is present, so the build is bit-identical to
    a feed that has been through neither transformation.
    """
    found = {n: os.path.join(feed_dir, n)
             for n in CV_SCALE_FILES if os.path.isfile(
                 os.path.join(feed_dir, n))}
    if not found:
        _log.info("   cv scales: none (feed is neither netted nor reconstructed)")
        return None

    ei = expand_edge_index(acc.edge_index, acc.node_index)
    ei = ei[(ei["region_from"] != ei["region_to"])
            & (ei["entity_from"] == "Flow")].copy()
    ei["root_time"] = ei["time"].astype(str)

    scale = np.ones(len(acc.edge_index), dtype=float)
    for name, path in found.items():
        df = pd.read_csv(path)
        df["root_time"] = df["time"].astype(str)
        j = ei.merge(
            df[["sector", "region_from", "region_to", "root_time", "cv_scale"]],
            left_on=["sector_from", "region_from", "region_to", "root_time"],
            right_on=["sector", "region_from", "region_to", "root_time"],
            how="inner")
        ids = j["edge_id"].to_numpy(dtype=int)
        scale[ids] *= j["cv_scale"].to_numpy(dtype=float)
        _log.info("   cv scale %-24s %s: %d root legs → %d edges "
                  "(median %.3f, max %.1f)", name, CV_SCALE_FILES[name],
                  len(df), len(j), float(j["cv_scale"].median()),
                  float(j["cv_scale"].max()))
    np.clip(scale, 1.0, MAX_CV_SCALE, out=scale)
    _log.info("   cv scale combined: %d edges scaled, max %.2f",
              int((scale > 1.0).sum()), float(scale.max()))
    return scale


ICSG_FEED = FeedSpec(
    feed_id               = "icsg",
    load_raw              = load_icsg_raw,
    load_tables           = load_icsg_tables,
    row_region            = ROW_REGION,
    aux_col               = "Supply_Use",
    aux_sides             = ICSG_AUX_SIDES,
    leg_filter            = icsg_leg_filter,
    # BACI-trade-share weights (ADR 0002 option D): None ⇒ uniform fan, which the fan
    # policy then refuses to distribute (ADR 0008). Attached by ICSG_SPEC,
    # with the observed-zero stamping (post_propagate).
    drop_unweighted_fans  = True,
)

# BACI has explicit from/to columns, so no aux discriminator; it is scoped to
# cross_region (mapped self-trade exclusion, ADR 0014).
BACI_FEED = FeedSpec(
    feed_id      = "baci",
    load_raw     = load_baci_raw,
    load_tables  = load_plain_tables,
    row_region   = ROW_REGION,
    edge_scope   = True,
    user_weights = baci_user_weights,
    cv_scale     = load_cv_scales,
    knobs        = {"MAX_CV_SCALE": MAX_CV_SCALE, "CV_SCALE_FILES": CV_SCALE_FILES},
)

# A single-region domestic feed: no aux discriminator.
CRUDE_ORE_FEED = FeedSpec(
    feed_id     = "crude_ore",
    load_raw    = load_crude_ore_raw,
    load_tables = load_plain_tables,
    row_region  = ROW_REGION,
)

# =============================================================================
# The observed zeros of the ICSG feed (#76–#97)
# =============================================================================

# #76: a weighted fan's domestic leg at trade-share weight 0 is an observed zero, covered
# at 0 with the net-stock seed's pricing (ADR 0040) on the usage U its fans distribute:
# σ = max(OBSERVED_ZERO_CV·|U|, OBSERVED_ZERO_FLOOR_KT). Mirrors Stage 2's
# STOCK_SEED_CV / STOCK_SEED_ABS_FLOOR_KT: change both or neither. The edges are on ICSG's
# content valuation, so the floor is in kt CC.
OBSERVED_ZERO_CV       = 0.01
OBSERVED_ZERO_FLOOR_KT = 0.3
# The stock-change legs: their zero-weight domestic leg is a supply-mix share (ADR 0043)
# whose zero the net-stock seed prices (ADR 0040), not an observed zero.
STOCK_SECTORS_TO       = LABELS.signed_sectors_to
# The products whose zero-weight domestic leg is an observed zero in a region that makes
# none of them, by its raw ICSG production (ADR 0024's bound): concentrate (#78) only.
# Cathode (#96) and anode are not stamped: #96's Cathode legs were measured and rejected
# (z² +37.8 % with the mine-output zeros, opt_20261021_105350_b1fea245; ADR 0024 am.),
# since they expose ICSG-usage gaps a zero cannot close.
OBSERVED_ZERO_SECTORS  = ("Concentrate",)
# The edges a region's own mine and SX-EW output leave on, as (process, product): the
# edges this feed books ICSG's Mining/Concentrate and SXEW/Cathode supply rows on. Where
# the region makes none of the product, the edge is an observed zero (#97, #31). The mine
# output zero, rejected on measurement in 2026-10, is the maintainer's decision since
# #200: a region-year ICSG covers and lists no mine for mines nothing (measured by #201,
# opt_20261119_130302_b20f0dba; ADR 0024 am.).
PRODUCTION_EDGES       = (("MF", "Concentrate"), ("SXEW", "CSXEW"))
# Regions whose zero is never a report: ROW is the sum of the members ICSG lists, with its
# "Others" rows among them.
AGGREGATE_REGIONS      = (ROW_REGION,)
# Other registered inputs that report a mine or an SX-EW plant: where one does, ICSG's
# missing row is missing data (a small producer under "Others"), and the output edge is
# not stamped (ADR 0019). The crude-ore feed reports mining wherever its ore mass is > 0;
# an ore-grade row reports the product its from-sector names, by region-year.
ORE_GRADE_ACTIVITY     = {"CO": "Concentrate", "SXEW": "CSXEW"}


# =============================================================================
# Observed zeros
# =============================================================================

def observed_zero_sigma(legs: pd.DataFrame, F_src: np.ndarray,
                        sigma_root: np.ndarray) -> np.ndarray:
    """σ of every observed zero, NaN on every other root edge (#76).

    ``legs`` lists the zero-weight domestic legs (``src_id``, ``edge_id``) of
    ``ConcordanceTable.zero_weight_domestic_legs``. Each edge is priced on the
    usage its fans distribute, ``U = Σ |F_src[src_id]|``: an aggregate region
    (ROW) fans each member country's row onto the same legs. A leg another fan
    feeds (``sigma_root > 0``) is a flow, not an observed zero.
    """
    edge = legs["edge_id"].to_numpy()
    usage = np.zeros(len(sigma_root))
    np.add.at(usage, edge, np.abs(F_src[legs["src_id"].to_numpy()]))
    out = np.full(len(sigma_root), np.nan)
    out[edge] = np.maximum(OBSERVED_ZERO_CV * usage[edge], OBSERVED_ZERO_FLOOR_KT)
    out[sigma_root > 0] = np.nan
    return out


def icsg_coverage(raw_df: pd.DataFrame, region_map_df: pd.DataFrame, years,
                  aggregate_of: dict) -> set[tuple[str, str]]:
    """The ``(region, year)`` pairs ICSG covers, where a missing production is a 0 (#97).

    A region is covered when any ICSG row maps to it, in any table and any year. ICSG's
    mine, smelter, refinery and SX-EW tables list every producing country by name, the
    small ones under "Others", so a region ICSG lists anywhere and not in a table that
    year produces none of that table's product. Years without any ICSG row for the region
    count too: Mauritania before 2006, Panama before 2019 and Botswana in 2019–20 had no
    mine. Not covered: ``AGGREGATE_REGIONS``, whose production is a sum of members; a root
    region no row maps to (Luxembourg, reported jointly with Belgium); and a region-year
    ICSG reports inside one of its own aggregate rows, ``aggregate_of``
    (``feedprep.reexport.icsg_aggregate_members``), a reporting gap (#67).
    """
    root = raw_df["Region"].map(dict(zip(region_map_df["src_region"],
                                         region_map_df["root_region"])))
    regions = set(root.dropna()) - set(AGGREGATE_REGIONS)
    return {(r, str(t)) for r in regions for t in years} - set(aggregate_of)


def reported_elsewhere(crude_ore_df: pd.DataFrame, crude_ore_region_map: pd.DataFrame,
                       ore_grade_df: pd.DataFrame) -> set[tuple[str, str, str]]:
    """``(product, region, year)`` where another registered input reports the output (#97).

    Mining (``Concentrate``) wherever the crude-ore feed's ore mass is > 0, and wherever
    an ore-grade row starts at ``CO``; SX-EW (``CSXEW``) wherever one starts at
    ``SXEW`` (``ORE_GRADE_ACTIVITY``). There ICSG's missing row is a gap, and a zero
    stamped on it would contradict that input (ADR 0019).
    """
    region = crude_ore_df["Region"].map(dict(zip(crude_ore_region_map["src_region"],
                                                 crude_ore_region_map["root_region"])))
    ore = crude_ore_df.assign(region=region, year=crude_ore_df["Year"].astype(str))
    ore = ore.groupby(["region", "year"])["Value"].sum()
    out = {("Concentrate", r, y) for (r, y), v in ore.items() if v > 0}
    rows = ore_grade_df[ore_grade_df["a_sector_from"].isin(list(ORE_GRADE_ACTIVITY))]
    out |= set(zip(rows["a_sector_from"].map(ORE_GRADE_ACTIVITY), rows["a_region_from"],
                   rows["a_time"].astype(str)))
    return out


def raw_production(inputs: InputRegistries, edges: pd.DataFrame) -> pd.DataFrame:
    """Raw ICSG production, CC, of every product the observed zeros test (#96, #97).

    ``icsg_raw_production`` reads it by ADR 0027's definitions, the ADR 0024 bound's own
    (cathode = refined + SX-EW, CSXEW = SX-EW supply), with an explicit 0 for every
    product in every region-year of ``edges``, so a row never depends on which edges the
    frame holds. Keyed ``root_sector_from`` = product.
    """
    products = sorted(set(OBSERVED_ZERO_SECTORS) | {p for _, p in PRODUCTION_EDGES})
    region_years = edges[["root_region_to", "root_time"]].drop_duplicates()
    grid = pd.concat([region_years.assign(root_sector_from=p) for p in products],
                     ignore_index=True)
    return icsg_raw_production(inputs, products, grid)


def _produces_none(product, region, time, production: pd.DataFrame,
                   covered: set) -> np.ndarray:
    """True where a covered region-year's ICSG production of ``product`` is 0.

    "A non-producer must say zero, not nothing" (ADR 0024). A missing production row is 0.
    """
    p = production.set_index(["root_sector_from", "root_region_to",
                              "root_time"])["production_cc"]
    key = pd.MultiIndex.from_arrays([np.asarray(product), np.asarray(region),
                                     np.asarray(time)])
    own = p.reindex(key).fillna(0.0).to_numpy()
    seen = pd.MultiIndex.from_arrays([np.asarray(region), np.asarray(time)]).isin(covered)
    return seen & (own == 0.0)


def non_producer_mask(edges: pd.DataFrame, production: pd.DataFrame, covered: set,
                      n_edges: int) -> np.ndarray:
    """Per root edge: True where a fan's zero-weight domestic leg may be an observed zero.

    The edge carries a product in ``OBSERVED_ZERO_SECTORS`` into a covered region-year
    that produces none of it (#78, #96). A zero-weight domestic leg anywhere else stays
    open to the imputer: in a producer it is the fan's residual where imports exceed
    usage, not an observation.

    ``edges``: ``edge_id, root_sector_from, root_region_to, root_time``; ``production``:
    ``raw_production``; ``covered``: ``icsg_coverage``.
    """
    none = _produces_none(edges["root_sector_from"], edges["root_region_to"],
                          edges["root_time"], production, covered)
    mask = np.zeros(n_edges, dtype=bool)
    mask[edges["edge_id"].to_numpy()] = (edges["root_sector_from"]
                                         .isin(OBSERVED_ZERO_SECTORS).to_numpy() & none)
    return mask


def production_zero_mask(edges: pd.DataFrame, production: pd.DataFrame, covered: set,
                         n_edges: int, elsewhere: set,
                         content: str = "CC") -> np.ndarray:
    """Per root edge: True on a covered non-producer's mine or SX-EW output (#97, #31).

    The edge is a ``PRODUCTION_EDGES`` pair in the content valuation (``content``, ``CC``:
    the valuation ICSG reports) in a covered region-year that produces none of the
    product, and no other input reports that output there (``elsewhere``, from
    ``reported_elsewhere``). Only the output edge is stamped; hard rows carry the zero up
    the chain. The efficiency bands (output ≥ eff_min · input) hold Ore→MF and Ore→SXEW at
    the output's zero, and the mass balances follow: MF's and SXEW's own leave their
    tailings nothing, the Ore node's takes Mining→Ore, Mining's takes CO→Mining, and
    CSXEW's takes CSXEW→CP. The conc relations take the Mass twins. Stamping any of these
    edges as well would price the same zero twice.

    ``edges``: ``edge_id, root_sector_from, root_sector_to, root_region_to, root_time,
    valuation``; ``production``: ``raw_production``; ``covered``: ``icsg_coverage``.
    """
    pair = pd.MultiIndex.from_frame(edges[["root_sector_from", "root_sector_to"]])
    out = edges[pair.isin(PRODUCTION_EDGES) & (edges["valuation"] == content).to_numpy()]
    key = [out["root_sector_to"], out["root_region_to"], out["root_time"]]
    mask = np.zeros(n_edges, dtype=bool)
    mask[out["edge_id"].to_numpy()] = (
        _produces_none(*key, production, covered)
        & ~pd.MultiIndex.from_arrays([k.to_numpy() for k in key]).isin(elsewhere))
    return mask


def stamp_observed_zeros(ct: ConcordanceTable, F_src: np.ndarray, result,
                         non_producer: np.ndarray, production_zero: np.ndarray) -> int:
    """Mark the feed's observed zeros on ``result`` and give them their σ (#76–#97).

    Two kinds: the zero-weight domestic legs ``non_producer`` allows, priced on their fans'
    usage (``observed_zero_sigma``), and the output edges ``production_zero`` marks. No fan
    distributes usage onto an output edge, so #78's rule leaves it the floor,
    ``OBSERVED_ZERO_FLOOR_KT``, the resolution ICSG reports at (ADR 0025). An edge the
    feed fills (``sigma_root > 0``) is a flow, never an observed zero. Sets
    ``result.observed_zero`` and overwrites ``result.sigma_root`` there, after
    propagation, so no per-edge CV multiplier reaches them. Returns their count.
    """
    legs = ct.zero_weight_domestic_legs(STOCK_SECTORS_TO)
    legs = legs[non_producer[legs["edge_id"].to_numpy()]]
    sigma0 = observed_zero_sigma(legs, F_src, result.sigma_root)
    sigma0[production_zero & ~(result.sigma_root > 0)] = OBSERVED_ZERO_FLOOR_KT
    result.observed_zero = ~np.isnan(sigma0)
    result.sigma_root[result.observed_zero] = sigma0[result.observed_zero]
    return int(result.observed_zero.sum())


# =============================================================================
# The complete ICSG feed
# =============================================================================

def load_trade_shares(inputs: InputRegistries, registry_dir: str):
    """Load the optional BACI-trade-share weights as user_weights_df.

    Returns (df, entry) or (None, None) when the artifact is not registered, so
    the ICSG build falls back to the uniform producer fan (unchanged behaviour).
    Raises ValueError when the weights were built from another BACI feed run or
    other input versions than those in force (#53). Run
    scripts/build_trade_shares.py to (re)generate it.
    """
    if TRADE_SHARES_ID not in inputs.params.ids():
        _log.info("   trade_shares : not registered — uniform fan")
        return None, None
    version_dir = inputs.params.resolve(TRADE_SHARES_ID)
    check_trade_share_parents(version_dir, inputs, registry_dir)
    df = pd.read_csv(version_dir / "params.csv")
    entry = inputs.params.entry(TRADE_SHARES_ID)
    _log.info("   trade_shares : %s v%s (code=%s, %s weight rows)", TRADE_SHARES_ID,
              entry["version"], entry["code"], f"{len(df):,}")
    return df, entry


def _trade_share_weights(ctx):
    """``FeedSpec.user_weights``: the BACI-trade-share weights and, when registered, the
    input entry they are recorded under in the run's parents."""
    df, entry = load_trade_shares(ctx.inputs, ctx.registry_dir)
    return df, ({} if entry is None else {TRADE_SHARES_ID: entry})


def _stamp_feed_observed_zeros(ctx):
    """``FeedSpec.post_propagate``: the observed zeros (#76–#97), after propagation.
    Returns the stamped result and the inputs the zeros were read from."""
    acc, raw_df, tables = ctx.acc, ctx.raw_df, ctx.tables
    ct, F_src, result = ctx.ct, ctx.F_src, ctx.result
    edges      = decoded_edges(acc)
    reader     = InputRegistries.load(root=ctx.input_root)
    ore_dir    = reader.feed.resolve(CRUDE_ORE_ID)
    input_ref  = {AGGREGATES_ID: reader.params.entry(AGGREGATES_ID),
                  CRUDE_ORE_ID:  reader.feed.entry(CRUDE_ORE_ID),
                  ORE_GRADE_ID:  reader.params.entry(ORE_GRADE_ID)}
    covered    = icsg_coverage(
        raw_df, tables["region_map"], sorted(edges["root_time"].unique()),
        icsg_aggregate_members(reader.params.resolve(AGGREGATES_ID) / "params.csv",
                               AGGREGATES_ID))
    elsewhere  = reported_elsewhere(
        pd.read_csv(ore_dir / "values.csv"),
        pd.read_excel(ore_dir / "conc.xlsx", sheet_name="region_map"),
        pd.read_csv(reader.params.resolve(ORE_GRADE_ID) / "params.csv",
                    sep=None, engine="python", dtype=str))
    production = raw_production(reader, edges)
    non_producer    = non_producer_mask(edges, production, covered, len(result.F_root))
    production_zero = production_zero_mask(edges, production, covered, len(result.F_root),
                                           elsewhere, acc.valuation_roles.content)
    n_zero = stamp_observed_zeros(ct, F_src, result, non_producer, production_zero)
    n_out  = int((result.observed_zero & production_zero).sum())
    _log.info("   observed zeros: %s in region-years ICSG covers that produce none of "
              "the product: %s domestic legs at trade-share weight 0 (#76, #78, #96), "
              "%s mine and SX-EW output edges (#97, #31)",
              f"{n_zero:,}", f"{n_zero - n_out:,}", f"{n_out:,}")
    return result, input_ref


# The complete copper ICSG feed: ICSG_FEED with the BACI-trade-share weights
# (user_weights) and the observed-zero stamping (post_propagate), whose module constants
# it records as its knobs (#210); they are defined below ICSG_FEED, so they are set here.
ICSG_SPEC = dataclasses.replace(
    ICSG_FEED, user_weights=_trade_share_weights,
    post_propagate=_stamp_feed_observed_zeros,
    knobs={"OBSERVED_ZERO_CV":       OBSERVED_ZERO_CV,
           "OBSERVED_ZERO_FLOOR_KT": OBSERVED_ZERO_FLOOR_KT,
           "STOCK_SECTORS_TO":       STOCK_SECTORS_TO,
           "OBSERVED_ZERO_SECTORS":  OBSERVED_ZERO_SECTORS,
           "PRODUCTION_EDGES":       PRODUCTION_EDGES,
           "AGGREGATE_REGIONS":      AGGREGATE_REGIONS,
           "ORE_GRADE_ACTIVITY":     ORE_GRADE_ACTIVITY})
