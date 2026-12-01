"""copper_inputs.py
=================
What copper's trade builders (``build_trade_shares.py``, ``build_baci_reexport.py``) and
the feed specs read from the registered inputs: the eff nominals, the raw-ICSG readers
(usage, intake, production, the refining-chain test), their recipes and the parents of the
trade-share weights. The labels are ``copper_labels``'; this module imports no other
application module.

Every reader takes the ``InputRegistries`` it resolves from, read-only; nothing here
reads the working directory.

Public API
----------
icsg_sector_key                                   ICSG's composite ``sector_map`` key
eff_nominals, eff_smelting                        The live eff params
icsg_raw_usage, icsg_intake_production, icsg_raw_production, production_recipes
chain_inconsistent_refining                       Raw-ICSG readers
trade_share_parents, check_trade_share_parents    The weights' parents
TRADE_SHARES_PARENT_FEEDS, TRADE_SHARES_PARENT_PARAMS, TRADE_SHARES_REBUILD
"""

from __future__ import annotations

import os

import pandas as pd

from copper_labels import BACI_ID, ICSG_ID, LABELS
from feedprep.run_context import latest_feed_run
from feedprep.trade_shares import (check_parents_record,
                                   trade_share_parents as _trade_share_parents)
from pysuto.input_registry import InputRegistries
from pysuto.relation.params import read_params

# The weights' parents: the inputs their lookups resolve.
TRADE_SHARES_PARENT_FEEDS  = (BACI_ID, ICSG_ID)
TRADE_SHARES_PARENT_PARAMS = ("conc", "eff")
TRADE_SHARES_REBUILD       = "python scripts/build_trade_shares.py"



def icsg_sector_key(proc: str, typ: str, supply_use: str) -> str:
    """Composite key for ICSG's ``sector_map``: disambiguates process+material combos."""
    if supply_use == "Supply":
        return proc
    if proc == "Smelting" and typ in ("Scrap", "Srap"):
        return "Smelting_Scrap"
    if proc == "Smelting":
        return "Smelting_Concentrate"
    if proc == "Refining" and typ == "Scrap":
        return "Refining_Scrap"
    if proc == "Refining":
        # ADR 0021: the refining Use row is total refined production placed on
        # the anode entering ER, not the matte entering CFR.
        return "Refining_Anode"
    return proc



# =============================================================================

def eff_nominals(inputs: InputRegistries) -> dict:
    """``{a_sector_to: nominal}`` of the live eff params' efficiency rows (ADR 0005:
    pooled inputs); the last row of a sector wins."""
    out = {}
    for row in read_params(inputs.params.resolve("eff") / "params.csv", ("efficiency",)):
        out[row.selectors["a_sector_to"]] = float(row.value_nominal)
    return out


def eff_smelting(inputs: InputRegistries) -> float:
    """`effsmelting` nominal from the live eff params (ADR 0005: pooled inputs); the first
    efficiency row into Smelting."""
    for row in read_params(inputs.params.resolve("eff") / "params.csv", ("efficiency",)):
        if row.selectors["a_sector_to"] == "Smelting":
            return float(row.value_nominal)
    raise ValueError("eff params: no efficiency row into Smelting")


def _icsg_raw(inputs: InputRegistries):
    """The registered ICSG input's raw rows and its concordance dir."""
    fdir = inputs.feed.resolve(ICSG_ID)
    return pd.read_csv(fdir / "values.csv"), fdir


def icsg_raw_usage(inputs: InputRegistries, sectors) -> pd.DataFrame:
    """Per-fan-group ICSG Use totals straight from the raw ICSG rows.

    Group key is the fan's ``(root_sector_from, root_sector_to,
    root_region_to, root_time)``: the input product (sector_map ``icsg_type``),
    the consumer process/boundary (``root_sector``), the mapped consumer region
    and the year. The builder's only source of usage: a distributed fan's
    ``F_root`` total reproduces it to 3.5e-16 relative (all 3,113 groups of
    ``feed_icsg_20261012_130637_fa562177``, 599 of them signed stock groups),
    but that feed run is built from these weights, so reading it after an ICSG
    change hands back the previous data. Signed stock rows (MESC, USC) keep
    their sign here; the caller fans them by magnitude.
    """
    raw, fdir = _icsg_raw(inputs)
    smap_df = pd.read_excel(fdir / "conc.xlsx", sheet_name="sector_map")
    rmap_df = pd.read_excel(fdir / "conc.xlsx", sheet_name="region_map")
    regmap = dict(zip(rmap_df["src_region"], rmap_df["root_region"]))
    smap = {r["src_sector"]: (r["icsg_type"], r["root_sector"])
            for _, r in smap_df[smap_df["supply_use"] == "Use"].iterrows()}

    u = raw[raw["Supply_Use"] == "Use"].copy()
    key = [icsg_sector_key(p, t, su) for p, t, su
           in zip(u["Process"], u["Type"], u["Supply_Use"])]
    u["root_sector_from"] = [smap.get(k, (None, None))[0] for k in key]
    u["root_sector_to"]   = [smap.get(k, (None, None))[1] for k in key]
    u["root_region_to"]   = u["Region"].map(regmap)
    u["root_time"]        = u["Year"].astype(str)
    u = u[u["root_sector_from"].isin(sectors) & u["root_region_to"].notna()]
    return (u.groupby(["root_sector_from", "root_sector_to",
                       "root_region_to", "root_time"])["Value"]
             .sum().rename("usage_raw").reset_index())


def chain_inconsistent_refining(inputs: InputRegistries,
                                k: float = 0.5) -> set[tuple[str, str]]:
    """Region-years whose ICSG refining feed contradicts their own smelting.

    A region-year's smelted matte must be refined at home or exported; ICSG
    reports both sides, and where

        refining_feed < k · eff_smelting · (smelting concentrate + scrap)

    the two series cannot both be right. Restoring the refining side as a
    covered prior there makes the Matte node's *hard* mass balance
    unsatisfiable at the priors, and the solver resolves it by collapsing the
    smelting chain (Russia 1995: 545.0 kt CC in vs 50.8 out; Iran 1996:
    116.0 vs 3.8). ADR 0020 therefore withholds the ADR-0018 fallback for
    those groups, leaving the fan undistributed as it was before.

    Read straight from the raw ICSG rows — no model state, so it can gate the
    feed build that produces that state. Returns ``{(root_region, year)}``.

    **Disabled by ADR 0021** (``WITHHOLD_CHAIN_INCONSISTENT``). Since refined
    production anchors ``Anode→ER`` rather than ``Matte→CFR``, a refining total
    below the region's smelting no longer makes any node unsatisfiable — it is
    the signature of an anode/blister exporter, and the matte's outlet is the
    observed anode export leg. Kept as a diagnostic, and so the remedy can be
    revived from one constant if the measurement calls for it.
    """
    raw, fdir = _icsg_raw(inputs)
    rmap = pd.read_excel(fdir / "conc.xlsx", sheet_name="region_map")
    raw["reg"] = raw["Region"].map(dict(zip(rmap["src_region"],
                                            rmap["root_region"])))
    raw["yr"] = raw["Year"].astype(str)
    raw = raw[raw["reg"].notna()]
    smelt = raw[raw["Process"] == "Smelting"].groupby(["reg", "yr"])["Value"].sum()
    refine = (raw[(raw["Process"] == "Refining") & (raw["Type"] == "Anode")]
              .groupby(["reg", "yr"])["Value"].sum())
    d = pd.concat([(smelt * eff_smelting(inputs)).rename("matte_in"),
                   refine.rename("matte_out")], axis=1).fillna(0.0)
    d = d[d["matte_in"] > 1.0]
    return set(d.index[d["matte_out"] < k * d["matte_in"]])


def production_recipes(mining, conc_in, scrap_sm, anode_in, scrap_cfr, sxew,
                       cathode_use, eff) -> tuple:
    """``(prod, use)`` per sector from the ICSG input series, all keyed (region, year).

        Concentrate  U = Smelting/Concentrate use       P = Mining/Concentrate supply
        Anode        U = Refining/Anode use (ADR 0021)
                     P = (matte + scrap into CFR) · eff_CFR
        Cathode      U = Semi + USC + MESC use          P = Refining/Anode use · eff_ER
                                                          + SXEW/Cathode supply
        Matte        U = max(P_matte, anode use ÷ eff_CFR − scrap into CFR)
                     — no ICSG series; a converter consumes at least its own
                     smelter's matte, and its anode output nets off the scrap it
                     also pools.       P = smelter intake · eff_Smelting
        CSXEW        no intake         P = SXEW/Cathode supply (the ICSG feed's
                                           non-producer test)

    CFR pools matte **and** scrap (ADR 0005), so anode production must count both:
    Belgium 2015 smelts 146 kt of scrap but feeds its converter a further 155 kt
    of scrap directly, and a matte-only reading puts its anode output at 139 kt
    against the 380 kt its own refinery consumes — a secondary refiner made to
    look like a pure importer.

    Cathode production carries NO second scrap term: ``anode_in`` is the total
    refined output ÷ eff_ER (ADR 0021), so the secondary refined copper is
    already inside it. The former ``+ Refining/Scrap · eff_CFR · eff_ER`` was
    right only while the Anode row was primary-only, and counted secondary
    refined twice — 17 % of world cathode production in 2024 (ADR 0030).
    """
    smelt_in = conc_in.add(scrap_sm, fill_value=0.0)
    matte_p  = smelt_in * eff["Smelting"]
    prod = {
        "Concentrate": mining,
        "Matte":       matte_p,
        "Anode":       matte_p.add(scrap_cfr, fill_value=0.0) * eff["CFR"],
        "Cathode":     (anode_in * eff["ER"]).add(sxew, fill_value=0.0),
        "CSXEW":       sxew,
    }
    use = {
        "Concentrate": conc_in,
        "Anode":       anode_in,
        "Cathode":     cathode_use,
        "Matte":       pd.concat(
            [matte_p,
             (anode_in / eff["CFR"]).subtract(scrap_cfr, fill_value=0.0).clip(lower=0.0)],
            axis=1).max(axis=1),
    }
    return prod, use


def icsg_intake_production(inputs: InputRegistries,
                           sectors=LABELS.netted_sectors) -> tuple:
    """ICSG intake ``U``, production ``P`` and the reported ``(sector, region)`` set.

    Read straight from the raw ICSG rows — no model state — so this can gate a
    feed build that produces that state, and so the trade-share builder can reuse
    the same definitions (ADR 0024's bound needs exactly this ``P``). The
    arithmetic lives in ``production_recipes``.
    """
    raw, fdir = _icsg_raw(inputs)
    rmap = pd.read_excel(fdir / "conc.xlsx", sheet_name="region_map")
    raw["reg"] = raw["Region"].map(dict(zip(rmap["src_region"], rmap["root_region"])))
    raw = raw[raw["reg"].notna()].copy()
    raw["yr"] = raw["Year"].astype(str)
    eff = eff_nominals(inputs)

    def ser(process, typ, supply_use):
        x = raw[(raw["Process"] == process) & (raw["Type"] == typ)
                & (raw["Supply_Use"] == supply_use)]
        return x.groupby(["reg", "yr"])["Value"].sum()

    prod, use = production_recipes(
        mining=ser("Mining", "Concentrate", "Supply"),
        conc_in=ser("Smelting", "Concentrate", "Use"),
        scrap_sm=ser("Smelting", "Scrap", "Use"),
        anode_in=ser("Refining", "Anode", "Use"),
        scrap_cfr=ser("Refining", "Scrap", "Use"),     # ADR 0021: scrap enters CFR
        sxew=ser("SXEW", "Cathode", "Supply"),
        cathode_use=ser("Semi", "Cathode", "Use")
                    .add(ser("USC", "Cathode", "Use"), fill_value=0.0)
                    .add(ser("MESC", "Cathode", "Use"), fill_value=0.0),
        eff=eff)

    intake, production, reported = {}, {}, set()
    for s in sectors:
        for (reg, yr), v in use.get(s, pd.Series(dtype=float)).items():
            intake[(s, reg, yr)] = float(v)
            reported.add((s, reg))
        for (reg, yr), v in prod[s].items():
            production[(s, reg, yr)] = float(v)
            reported.add((s, reg))
    return intake, production, reported


def icsg_raw_production(inputs: InputRegistries, sectors,
                        edges: pd.DataFrame) -> pd.DataFrame:
    """Per (product, consumer region, year) that region's own ICSG production, CC.

    The ICSG ``F_root`` carries a producing-process → product edge only where ICSG
    anchors one: there is no ICSG-anchored ``CP→Cathode`` edge, so cathode production
    is invisible to it (the ICSG feed's non-producer test reads this frame too).
    This reads the raw ICSG rows instead, through the definitions ADR 0027 states
    (cathode = refined + SX-EW; anode = smelter intake · eff_Smelting · eff_CFR),
    and is the *same* helper the re-export netting uses for its ``P`` — one function,
    so the two can never drift apart.

    **A region ICSG does not report is a region that produces none, and the row
    must say so explicitly.** ADR 0024's guard reads a *missing* row as "unknown"
    and declines to bound; a raw-ICSG lookup returns nothing at all for Germany
    or Korea, which mine no concentrate — so emitting only the rows ICSG carries
    silently un-bounds exactly the phantom-mine regions the bound exists for
    (measured: Concentrate/Germany 0 → 38,731 z², Korea's phantom mine 149 →
    2,173 kt). The frame therefore spans every group the fan covers, defaulting
    to 0.0, which is what the `F_root` reading did implicitly.
    """
    _, production, _ = icsg_intake_production(inputs, sectors)
    grid = (edges.loc[edges["root_sector_from"].isin(sectors),
                      ["root_sector_from", "root_region_to", "root_time"]]
            .drop_duplicates().copy())
    grid["root_time"] = grid["root_time"].astype(str)
    grid["production_cc"] = [
        max(0.0, float(production.get((s, r, t), 0.0)))
        for s, r, t in zip(grid["root_sector_from"], grid["root_region_to"],
                           grid["root_time"])]
    cols = ["root_sector_from", "root_region_to", "root_time", "production_cc"]
    return grid[cols].reset_index(drop=True)


# =============================================================================
# The trade-share weights' parents
# =============================================================================

def trade_share_parents(inputs: InputRegistries, registry_dir: str) -> dict:
    """The parents the trade-share weights are built from, as they stand now: the newest
    BACI feed run under ``registry_dir`` and the input versions in force."""
    run = latest_feed_run(registry_dir, BACI_ID)
    return _trade_share_parents(os.path.basename(run), inputs,
                                TRADE_SHARES_PARENT_FEEDS, TRADE_SHARES_PARENT_PARAMS)


def check_trade_share_parents(version_dir, inputs: InputRegistries,
                              registry_dir: str) -> None:
    """Raise unless the weights at *version_dir* were built from the BACI feed run and
    input versions now in force."""
    check_parents_record(version_dir, lambda: trade_share_parents(inputs, registry_dir),
                         TRADE_SHARES_REBUILD)

