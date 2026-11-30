"""yearbook_common.py
==================
What the ICSG yearbook layouts of 2005 and 2014 share: the stock, exchange and price
tables (``icsg_2005.py``, ``icsg_2014.py``); each layout passes its own differences as
arguments.

The tables are the same in every layout of this family and differ only in the printing
of one cell or one header row, so the cleaners live here once.
"""
from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from icsg_labels import (EXCHANGE_REGIONS, STOCK_REGION_LABELS, STOCK_TYPE_LABELS,
                         SUMMARY_ROW_REGIONS)
from pysuto.logging import get_logger

logger = get_logger(__name__)


class VintageTables(NamedTuple):
    """The three tables one yearbook yields, before the vintages are combined.

    ``flows``  Region, Type, Year, Value, Process, Supply_Use, Unit (kt Cu).
    ``stocks`` Type, Region, Year, Value, Unit, Stock_type: one stock level per row.
    ``prices`` Year, Value, Exchange_type, Unit, Value_type.
    """
    flows:  pd.DataFrame
    stocks: pd.DataFrame
    prices: pd.DataFrame


class Sheet(NamedTuple):
    """One raw flow sheet with what its cleaner needs to know about it.

    ``df``        the sheet as ``read_excel`` returns it.
    ``name``      the sheet's name in the workbook (the layouts treat some by name).
    ``process``   the process of the table: Mining, Smelting, Refining, SXEW or Semi.
    ``flow_type`` ``Supply`` or ``Use``.
    ``columns``   the workbook's header cells -> the table's column names.
    """
    df:        pd.DataFrame
    name:      str
    process:   str
    flow_type: str
    columns:   dict


# A source cell the workbook prints over several lines or with a doubled letter -> the type
# it names. Every layout prints these; each adds the spellings of its own.
FLOW_TYPE_RENAME = {
    "SSecondary":                           "Secondary",
    "Primaryy":                             "Primary",
    "Primary Secondary":                    "Primary\nSecondary",
    "Electrowon Primary":                   "Electrowon\nPrimary",
    "Electrowon Primary Secondary":         "Electrowon\nPrimary\nSecondary",
    "Electrowon\nPrimary Secondary":        "Electrowon\nPrimary\nSecondary",
    "Electrowon Primary\nSecondary":        "Electrowon\nPrimary\nSecondary",
    "Electrowon_x000d_\nPrimary Secondary": "Electrowon\nPrimary\nSecondary",
    "Electrowon Primary_x000d_\nSecondary": "Electrowon\nPrimary\nSecondary",
}


def drop_unnamed_columns(df):
    """Label the columns as text and drop those the workbook left without a header."""
    df = df.copy()
    df.columns = df.columns.astype(str)
    return df.loc[:, ~df.columns.str.contains("^Unnamed")]


def cut_at_footer(df, pattern):
    """The rows above the first row whose first cell matches ``pattern``: the footer
    ("Source: ICSG ...") closes every sheet's table."""
    footer = df[df.iloc[:, 0].astype(str).str.contains(pattern, na=False)].index
    return df.iloc[:footer[0]].copy() if len(footer) else df


def drop_aggregate_rows(df, pattern):
    """Drop the rows whose region cell matches ``pattern`` (world, totals, groups)."""
    return df[~df["Region"].astype(str).str.contains(pattern, case=False, na=False)]


def numeric_values(values):
    """Text cells -> numbers: thousands separators go, what is no number becomes NaN."""
    return (values.replace("", np.nan).astype(str).str.replace(",", "", regex=False)
                  .pipe(pd.to_numeric, errors="coerce"))


def drop_redundant_totals(df):
    """Drop a ``Total`` row where its region-year has another type with a nonzero value;
    a total with no such type stays."""
    total = df["Type"].str.contains(r"\bTotal\b", case=False, na=False)
    has_specific = ((~total) & df["Value"].notna() & (df["Value"] != 0)
                    ).groupby([df["Region"], df["Year"]]).transform("any")
    return df[~(total & has_specific)]


def checks_stocks(df):
    """Log a stock table that breaks its own rules: duplicates, NaN, a non-integer
    year or a negative level. The table is returned unchanged by the caller."""
    #1 there is per Type Region Stock_type Year a unique value
    duplicates = df[df.duplicated(subset=["Type", "Region", "Stock_type", "Year"],
                                  keep=False)]
    if not duplicates.empty:
        logger.warning("Duplicate entries found for the same Type, Region, Stock_type, "
                       f"Year combination:\n{duplicates}")

    # there are NaN anywhere
    if df.isnull().any().any():
        logger.warning("NaN values found in the DataFrame")
    # Year col is int and there are no negative values in Value column
    if not pd.api.types.is_integer_dtype(df["Year"]):
        logger.warning("Year column is not of integer type")

    if (df["Value"] < 0).any():
        logger.warning("Negative values found in Value column")


def promote_year_row(df_raw, label_row, first_data_row):
    """Label the columns of a sheet read without a header by its year row.

    The 2005 workbook's exchange sheet is read with ``header=0``: row ``label_row``
    holds the years and the data start at ``first_data_row`` (the rows between are
    the sheet's title lines).
    """
    df = df_raw.copy()
    df.columns = df.iloc[label_row, :].to_list()
    return df.iloc[first_data_row:, :].reset_index(drop=True)


def clean_exchange_stocks(df_raw):
    """The exchange stock table (LME, COMEX, SHFE) as one level per location and year.

    ``df_raw`` has the years as column labels (``promote_year_row`` where the sheet is
    read without them): the rows below the label ``COMEX`` belong to the COMEX, those
    below ``SHFE`` to the SHFE and the rows above to the LME. COMEX stocks count as
    ``United States``, SHFE stocks as ``China``. A reported zero is a level.
    """
    df = df_raw.copy()

    df = df.rename(columns={df.columns[0]: "Region"})

    # ==== Identify exchange blocks ====

    current_exchange = "LME"   # default (everything before COMEX)
    exchange_list = []

    for val in df["Region"]:

        val_str = str(val).strip().upper()

        if val_str == "COMEX":
            current_exchange = "COMEX"
            exchange_list.append(current_exchange)
            continue

        if val_str == "SHFE":
            current_exchange = "SHFE"
            exchange_list.append(current_exchange)
            continue

        exchange_list.append(current_exchange)

    df["Exchange_type"] = exchange_list

    # ==== Remove header and total rows ====
    df = df[
        ~df["Region"].str.contains(
            r"LONDON METAL EXCHANGE|TOTAL|Total",
            case=False,
            na=False
        )
    ]

    # ==== Identify year columns ====
    year_cols = [c for c in df.columns if re.match(r"^\d{4}$", str(c))]

    # ==== Melt to long format ====
    df_long = df.melt(
        id_vars=["Region", "Exchange_type"],
        value_vars=year_cols,
        var_name="Year",
        value_name="Value"
    )

    # ==== Clean numeric values ====
    df_long["Value"] = (
        df_long["Value"]
        .astype(str)
        .str.replace(",", ".", regex=False)   # comma is the decimal mark
    )

    df_long["Value"] = pd.to_numeric(df_long["Value"], errors="coerce")
    df_long = df_long.dropna(subset=["Value"])

    # ==== Assign correct Region for COMEX / SHFE ====
    df_long["Region"] = df_long["Region"].str.strip()

    df_long.loc[df_long["Exchange_type"] == "COMEX", "Region"] = EXCHANGE_REGIONS["COMEX"]
    df_long.loc[df_long["Exchange_type"] == "SHFE", "Region"] = EXCHANGE_REGIONS["SHFE"]

    # ==== Build final clean table ====
    df_clean = pd.DataFrame({
        "Stock_type": "exchanges",
        "Exchange_type": df_long["Exchange_type"],
        "Region": df_long["Region"],
        "Year": pd.to_numeric(df_long["Year"], errors="coerce"),
        "Value": df_long["Value"],
        "Unit": "kt"
    })

    df_clean = df_clean.reset_index(drop=True)

    # stock_type upper letter
    df_clean["Stock_type"] = df_clean["Stock_type"].str.title()
    #rename exchange type col in type
    df_clean = df_clean.rename(columns={"Exchange_type": "Type"})

    # filter NaN; a reported zero is a level
    df_clean = df_clean[df_clean["Value"].notna()].reset_index(drop=True)
    return df_clean

def clean_copper_price_table(df_raw, exchange_map):
    """The annual copper price table: one row per year, exchange, unit and value type.

    ``exchange_map`` maps the position of a price column (``Price_1`` for the first
    column after the year column) to ``(exchange, unit)``: the layouts print the
    columns in the order of their own header, which the sheet does not name. A year
    outside a HIGHS or LOWS block, as every SHFE year, is an annual average.
    """

    df = df_raw.copy()


    # ==== Force proper column names ====

    # First column = year/period column
    df = df.rename(columns={df.columns[0]: "Year_raw"})

    # Rename remaining columns generically
    value_cols = []
    for i, col in enumerate(df.columns[1:], start=1):
        new_name = f"Price_{i}"
        df = df.rename(columns={col: new_name})
        value_cols.append(new_name)

    # Ensure Year_raw is a Series
    if isinstance(df["Year_raw"], pd.DataFrame):
        df["Year_raw"] = df["Year_raw"].iloc[:, 0]

    df["Year_raw"] = df["Year_raw"].astype(str).str.strip()

    # ==== Identify Annual blocks ====

    df["Type"] = np.where(
        df["Year_raw"].str.contains("ANNUAL", case=False, na=False),
        df["Year_raw"],
        np.nan
    )

    df["Type"] = df["Type"].ffill()

    # ==== Extract numeric years ====

    df["Year"] = pd.to_numeric(df["Year_raw"], errors="coerce")

    df = df[df["Year"].notna()]
    df["Year"] = df["Year"].astype(int)

    # ==== Melt to long ====

    df_long = df.melt(
        id_vars=["Year", "Type"],
        value_vars=value_cols,
        var_name="Column",
        value_name="Value"
    )

    # ==== Clean numeric values ====

    df_long["Value"] = (
        df_long["Value"]
        .astype(str)
        .str.replace(",", "", regex=False)
    )

    df_long["Value"] = pd.to_numeric(df_long["Value"], errors="coerce")

    df_long = df_long[df_long["Value"].notna()]

    # ==== Map columns to exchanges ====

    df_long["Exchange_type"] = df_long["Column"].map(
        lambda x: exchange_map.get(x, ("Unknown", None))[0]
    )

    df_long["Unit"] = df_long["Column"].map(
        lambda x: exchange_map.get(x, ("Unknown", None))[1]
    )

    # ==== Clean value type ====
    df_long["Value_type"] = (
        df_long["Type"]
            .str.replace("ANNUAL ", "", regex=False)
            .str.replace("AVERAGES", "AVERAGE", regex=False)
            .str.title()
    )

    # SHFE (and any exchange with no HIGHS/LOWS block) defaults to Average
    df_long["Value_type"] = df_long["Value_type"].fillna("Average")
    # ==== Final output ====

    df_long = df_long[
        ["Year", "Value", "Exchange_type", "Unit", "Value_type"]
    ]

    df_long = df_long.sort_values(
        ["Year", "Exchange_type", "Value_type"]
    ).reset_index(drop=True)

    return df_long

def clean_pmc_stocks(df_raw, split_cell=r"_x000d_\n", us_producers_from_total=False):
    """The producer, merchant and consumer stock table: one level per region, type, year.

    A cell of the first column can hold several "Region (type)" entries, and the value
    cells hold one value for each; ``split_cell`` is the regular expression that cuts a
    cell into its entries (the 2005 layout also cuts where a bracket closes and a new
    region follows on the same line, as in Korea's "... (producers) Korean Rep.
    (merchants) ..."). A region's printed total is a level of type ``Total``.

    ``us_producers_from_total`` replaces every U.S. producers level by U.S. Total minus
    U.S. consumers: the 2014 workbook prints that row with superimposed digits
    (1010.33 for 10.4, 1212.99 for 12.9) in its sheets ``Sheet28`` and ``Sheet42``; the
    2005 workbook prints it cleanly.
    """
    df = df_raw.copy()

    # ==== 1. Promote first row as header and clean ====
    header = (
        df.iloc[0]
        .astype(str)
        .str.replace(r"_x000d_", " ", regex=True)
        .str.replace("\n", " ", regex=False)
        .str.strip()
    )
    df.columns = header

    # identify last row with 'TOTAL COUNTRY STOCKS'
    total_row = df[df[df.columns[0]].str.contains("TOTAL COUNTRY STOCKS", na=False)].index

    # if found, keep only rows before this row
    if not total_row.empty:
        df = df.iloc[1:total_row[0], :].reset_index(drop=True)
    
    # ==== 2. Keep only rows with meaningful first column ====
    df = df[df[df.columns[0]].notna()]

    # ==== 3. Identify year columns ====
    year_cols = [
        c for c in df.columns
        if str(c).replace(".", "", 1).isdigit()
        and 1900 <= int(float(c)) <= 2100
    ]

    # ==== 4. Melt to long format ====
    df_long = df.melt(
        id_vars=[df.columns[0]],
        value_vars=year_cols,
        var_name="Year",
        value_name="Value"
    )
    df_long = df_long[df_long["Value"].notna()]

    # ==== 5. Explode multi-value rows ====
    def explode_row(row):
        parts = re.split(split_cell, str(row[df.columns[0]]))
        # Split multiple values in Value column
        values = str(row["Value"]).replace(",", "").split("_x000d_\n")
        # If numbers don't match parts, pad with NaN
        if len(values) < len(parts):
            values += [np.nan] * (len(parts) - len(values))
        elif len(values) > len(parts):
            # Sometimes the last part is "total", ignore it
            values = values[:len(parts)]
        # Create exploded rows
        exploded = []
        for p, v in zip(parts, values):
            exploded.append({"STOCK_TYPE_AND_COUNTRY": p.strip(), "Year": row["Year"],
                             "Value": float(v)})
        return exploded

    exploded_rows = []
    for _, r in df_long.iterrows():
        exploded_rows.extend(explode_row(r))

    df_exp = pd.DataFrame(exploded_rows)

    # ==== 6. Parse Region and Stock_type ====
    def parse_stock_region(x):
        # Skip summary and source rows
        if re.search(r"summary|sources", x, re.IGNORECASE):
            return pd.Series([np.nan, np.nan])
        match = re.match(r"(.*?)[ ]*\((.*?)\)", x)
        if match:
            region = match.group(1).strip()
            stype = match.group(2).strip().lower()
            return pd.Series([region, stype])
        # a region's printed total ("Japan Total", "Germany Total  3/") is a level
        match = re.match(r"(.*?)\s+total\b", x, re.IGNORECASE)
        if match:
            return pd.Series([match.group(1).strip(), "total"])
        if re.search(r"total", x, re.IGNORECASE):
            return pd.Series([np.nan, np.nan])
        return pd.Series([x.strip(), np.nan])

    df_exp[["Region", "Stock_type"]] = (
        df_exp["STOCK_TYPE_AND_COUNTRY"].apply(parse_stock_region))

    # ==== 7. Drop rows with NaN Region or Value ====
    df_exp = df_exp.dropna(subset=["Region","Value"])

    # ==== 8. Map known exchanges ====
    df_exp["Region"] = df_exp["Region"].replace(SUMMARY_ROW_REGIONS)

    # ==== 9. Fill unknown Stock_type if possible ====
    df_exp["Stock_type"] = df_exp["Stock_type"].fillna("unknown")

    # ==== 10. Add Unit ====
    df_exp["Unit"] = "kt"

    # ==== 11. Keep only final columns ====
    df_clean = df_exp[["Stock_type","Region","Year","Value","Unit"]]
    df_clean["Year"] = pd.to_numeric(df_clean["Year"], errors="coerce")
    df_clean = df_clean.dropna(subset=["Year"]).reset_index(drop=True)
    

    # replace unknown with total and make the first letter in Stock_type large
    df_clean["Stock_type"] = df_clean["Stock_type"].replace("unknown", "Total")
    df_clean["Stock_type"] = df_clean["Stock_type"].str.title()

    # rename stock stype to type
    df_clean = df_clean.rename(columns={"Stock_type": "Type"})
    df_clean["Stock_type"] = "PMC"

    df_clean["Type"] = df_clean["Type"].replace(STOCK_TYPE_LABELS)
    df_clean["Region"] = df_clean["Region"].replace(STOCK_REGION_LABELS)

    # a reported zero is a level
    df_clean = df_clean[df_clean["Value"].notna()].reset_index(drop=True)


    #make year an int col
    df_clean["Year"] = df_clean["Year"].astype(int)

    if us_producers_from_total:
        us_producers = (df_clean["Region"] == "U.S.") & (df_clean["Type"] == "Producers")
        if us_producers.any():
            us = df_clean[df_clean["Region"] == "U.S."].pivot(index="Year", columns="Type",
                                                              values="Value")
            derived = df_clean.loc[us_producers, "Year"].map(us["Total"] - us["Consumers"])
            if derived.isna().any():
                missing = sorted(df_clean.loc[us_producers, "Year"][derived.isna()])
                raise ValueError("U.S. producer stocks need U.S. Total and U.S. "
                                 "(consumers) "
                                 f"in every year; missing for {missing}")
            df_clean.loc[us_producers, "Value"] = derived

    return df_clean
