"""icsg_comb.py
============
Combine the per-vintage ICSG tables of ``VintageTables`` into one flows, one stocks and one
prices table.

``combine_vintages`` renames the regions and the flow types, keeps the newest vintage's
value of every flow cell and the stock levels of every vintage. The region renames are
``icsg_labels.COMBINED_LABELS``.
"""
from __future__ import annotations

import pandas as pd

from icsg_labels import COMBINED_LABELS

PRICE_RENAME = {
# COMEX prices
"COMEX HG, 1st Pos.": "COMEX_1st",
"COMEX 1M Settlement": "COMEX_1M",

# LME prices
"LME Grade A, Cash": "LME_Cash",
"LME Settlement": "LME_Settlement",
"LME 3M Offer": "LME_3M",

# U.S. producer prices
"U.S. Producer Price": "US_Prod",
"U Producer Price": "US_Prod",

# Shanghai Futures Exchange
"SHFE Cash": "SHFE_Cash"
}

UNIT_MAP = {
    "LME Grade A, Cash": "$/metric tonne",
    "LME Settlement": "$/metric tonne",
    "LME 3M Offer": "$/metric tonne",
    "COMEX HG, 1st Pos.": "cents/pound",
    "COMEX 1M Settlement": "cents/pound"
}

UNIT_RENAME = {
    # LME / USD per metric tonne
    "$/metric tonne": "USD/t",
    "US$/ metric tonne": "USD/t",
    
    # COMEX copper / cents per pound
    "Cents/pound": "cents/lb",
    "cents/pound": "cents/lb",

    # Shanghai / Yuan per metric tonne
    "Yuan/ metric tonne": "CNY/t"
}



#stored as (Flow, Process)
# SX-EW is already stored under its own process; ICSG repeats it under these
SKIP_PAIRS = [("SX-EW", "Mining"),
              ("Mine SX-EW", "Mining"),
              ("SX-EW", "Refining"),
              ("Refinery SX-EW", "Refining"),
              ("Electrowon", "Refining")
              ]
#indexed flow old, process old: flow new
REN_TYPE ={("Low-grade", "Smelting"):"Primary",
           ("Smelter Primary", "Smelting"): "Primary",
           ("Smelter Second.", "Smelting"): "Secondary",

           ("Refinery Second.","Refining"): "Secondary",
           ("Refinery Primary", "Refining"): "Primary",
           ("Cu Alloy", "Semi"): "Copper Alloy"
        
             }


def rename_types(s, f):
    """Clean types and rename flow types."""

    # remove missing types in stocks
    s = s[s["Type"].notna()].copy()

    skip_set = set(SKIP_PAIRS)

    # drop unwanted (Type, Process) pairs
    mask = ~pd.MultiIndex.from_frame(f[["Type","Process"]]).isin(skip_set)
    f = f.loc[mask].copy()

    # rename flow types
    key = list(zip(f["Type"], f["Process"]))
    f["Type"] = [REN_TYPE.get(k, t) for k, t in zip(key, f["Type"])]

    return s.reset_index(drop=True), f.reset_index(drop=True)






def rename_regions(s, f):
    """Standardize region names."""

    s["Region"] = s["Region"].replace(COMBINED_LABELS)
    f["Region"] = f["Region"].replace(COMBINED_LABELS)

    s = s.dropna(subset=["Region"])
    f = f.dropna(subset=["Region"])

    return s, f


def stock_levels(s):
    """Stock levels of every vintage, printed totals included.

    process_icsg.py differences each vintage on its own and decides there what a
    printed total counts as; keeping only the newest vintage's level of a year
    left the first year of every later vintage without a net addition.
    """
    key = ["Region", "Type", "Year", "Stock_type", "Unit", "Year_loaded_from_file"]
    dup = s.duplicated(subset=key, keep=False)
    if dup.any():
        raise ValueError(f"two stock levels for one series and year in one vintage:\n"
                         f"{s[dup].to_string()}")
    return s.sort_values(key, kind="mergesort").reset_index(drop=True)

def clean_prices(p):
    """Clean price dataframe."""

    p["Type"] = p["Exchange_type"].replace(PRICE_RENAME)

    # object: an all-missing Unit column is float64, which refuses the unit labels on pandas 3
    p["Unit"] = p["Unit"].astype(object)
    mask = p["Unit"].isna()
    p.loc[mask, "Unit"] = p.loc[mask, "Exchange_type"].map(UNIT_MAP)

    p = p.drop(columns="Exchange_type")

    cols = ["Type", "Year", "Value", "Value_type", "Unit", "Year_loaded_from_file"]
    p = p[cols]

    p["Unit"] = p["Unit"].replace(UNIT_RENAME)

    return p


def remove_total_if_specific_exists(df):
    """Drop Total when specific types exist."""

    group_cols = ["Region", "Process", "Year", "Supply_Use"]

    # a zero specific is a revision marker, not a value: it must not drop a Total
    has_specific = (
        (df["Type"].ne("Total") & df["Value"].ne(0))
        .groupby(df[group_cols].apply(tuple, axis=1))
        .transform("any")
    )

    df = df.loc[~((df["Type"] == "Total") & has_specific)]

    return df.reset_index(drop=True)


def sum_renamed_collisions(f, f_key):
    """Rows of ONE vintage that REN_TYPE folded onto the same key are summed.

    'Low-grade' smelter feed is renamed to 'Primary', so a region reporting both
    ends up with two rows sharing (Region, Type, Process, Supply_Use, Year).
    They are two feed streams of one process, so they add.  The cross-vintage
    dedup that follows cannot tell them from a restatement and dropped one,
    reading Zambia's primary smelter 2004-2007 as 20 / 10 / 10 / 1.8 kt instead
    of 280 / 245 / 290 / 224 while its mines produced 320-350.
    """
    return f.groupby(f_key + ["Year_loaded_from_file"], as_index=False,
                     dropna=False)["Value"].sum()[f.columns]


def latest_vintage(f, f_key):
    """The newest vintage's value of every flow cell; a revision to zero removes it.

    The parsers keep exact zeros so that a later yearbook's revision to zero
    supersedes an older value here.  Dropped at parse, the 2025 yearbook's zero
    for DR Congo's primary refining 2015-2022 let the 2023 yearbook's 35 kt
    survive.  Zeros go after the dedup, so downstream a zero is still
    "not reported".
    """
    f = (f.sort_values("Year_loaded_from_file", kind="mergesort")
          .drop_duplicates(subset=f_key, keep="last"))
    return f[f["Value"] != 0].reset_index(drop=True)


def combine_vintages(tables):
    """The tables of every vintage -> ``(stocks, flows, prices)``, each on one table.

    Parameters
    ----------
    tables : mapping of vintage (the year of the yearbook, an int) to its
        ``VintageTables``.

    Returns
    -------
    stocks : the stock levels of every vintage (``stock_levels``).
    flows : one row per flow cell, the newest vintage's value; a revision to zero
        removes the cell (``latest_vintage``).
    prices : one row per price, year and value type, the newest vintage's.
    All three carry ``Year_loaded_from_file``, the vintage of each row.
    """
    ps, ss, fs = [], [], []

    for y in sorted(tables):
        p = tables[y].prices.copy()
        p["Year_loaded_from_file"] = y
        ps.append(p)

        f = tables[y].flows.copy()
        f["Year_loaded_from_file"] = y
        fs.append(f)

        s = tables[y].stocks.copy()
        s["Year_loaded_from_file"] = y
        ss.append(s)

    s = pd.concat(ss, ignore_index=True)
    f = pd.concat(fs, ignore_index=True)
    p = pd.concat(ps, ignore_index=True)

    # ==== clean flows + stocks ====

    s, f = rename_regions(s, f)
    s, f = rename_types(s, f)

    f = remove_total_if_specific_exists(f)

    # types
    s["Year"] = s["Year"].astype(int)
    f["Year"] = f["Year"].astype(int)

    s["Year_loaded_from_file"] = s["Year_loaded_from_file"].astype(int)
    f["Year_loaded_from_file"] = f["Year_loaded_from_file"].astype(int)

    s["Value"] = s["Value"].astype(float)
    f["Value"] = f["Value"].astype(float)

    # dedup keys
    f_key = [c for c in f.columns if c not in ["Year_loaded_from_file", "Value"]]

    s = stock_levels(s)

    f = sum_renamed_collisions(f, f_key)

    f = latest_vintage(f, f_key)

    if f.duplicated(subset=f_key).any():
        raise ValueError("duplicate flow rows after the vintage dedup")

    # ==== prices ====

    p = clean_prices(p)

    p_key = [c for c in p.columns if c != "Year_loaded_from_file"]

    p = (
        p.sort_values("Year_loaded_from_file", kind="mergesort")
        .drop_duplicates(subset=p_key, keep="last")
        .reset_index(drop=True)
    )

    if p.duplicated(subset=p_key).any():
        raise ValueError("duplicate price rows after the vintage dedup")

    return s, f, p
