"""icsg_2023f.py
=============
ICSG 2023 and 2025 yearbooks (one layout, ``ICSG 2023 Statistical Yearbook.xlsx`` and
``ICSG 2025 Statistical Yearbook.xlsx``): sheet-to-table parser.

``read_yearbook(path)`` reads one workbook and returns its flows, stocks and prices as a
``VintageTables`` in memory; ``icsg_yearbooks.parse_yearbooks`` combines the vintages and
``icsg_clean.py`` writes the registered table. Nothing is written here.

Run it through ``icsg_clean.py --baci-version N`` (the entry is
``icsg_yearbooks.parse_yearbooks``, which lists this reader in ``YEARBOOKS``).

Values are kt Cu: the parse stamps ``Unit = 'kt'`` and the icsg feed's ``valuation_map``
reads it as CC (contained copper), not gross mass.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from icsg_labels import EXCHANGE_REGIONS, YEARBOOK_LABELS
from yearbook_common import (Sheet, VintageTables, cut_at_footer, drop_aggregate_rows,
                             drop_redundant_totals, drop_unnamed_columns)

# The flow sheets: sheet -> [process, supply/use]. Sheets '8.Stock' and '9.Price' hold the
# stocks and the prices.
FLOW_SHEETS = {
    "3.Mine": ["Mining", "Supply"],
    "4.Sml": ["Smelting", "Supply"],
    "5.Ref": ["Refining", "Supply"],
    "6.SXEW": ["SXEW", "Supply"],
    "7.Usage": ["Semi", "Use"],
    "10.Semis": ["Semi", "Supply"],
}

# The header row of a sheet, counted from the top: two title lines sit above the column
# header of the flow sheets and of the stock sheet; the price sheet has no header row
# (``clean_prices_struc`` reads its exchange names from the second row).
HEADER_ROW = 2

# The region cells of these rows are no country: the world, a total or a group.
AGGREGATE_ROWS = r"\b(TOTALS?|WORLD|Other|OthOtheersrs|EUROPEAN|EU|By)\b"

# The labels the workbook gives the first columns, as the table's own names.
COLUMN_NAMES = {
    "COUNTRY": "Region",
    "Source": "Type",
    "Feed": "Type",
    "Semis": "Type",
}


def read_yearbook(path):
    """One 2023-layout yearbook workbook at ``path`` -> a ``VintageTables``.

    Parameters
    ----------
    path : the ``ICSG 2023 Statistical Yearbook.xlsx`` or ``ICSG 2025 Statistical
        Yearbook.xlsx`` workbook (the layout is the same).

    Returns
    -------
    VintageTables with ``flows`` (the six flow sheets), ``stocks`` and ``prices``.
    """
    stocks = clean_stock(pd.read_excel(path, sheet_name="8.Stock", header=HEADER_ROW))
    prices = clean_prices_struc(pd.read_excel(path, sheet_name="9.Price"))
    flows = [clean_flows(Sheet(pd.read_excel(path, sheet_name=sheet, header=HEADER_ROW),
                               sheet, process, flow_type, COLUMN_NAMES))
             for sheet, (process, flow_type) in FLOW_SHEETS.items()]
    return VintageTables(pd.concat(flows, ignore_index=True), stocks, prices)


def clean_prices_struc(df_raw):

    df = df_raw.copy()

    # real exchange column names
    exchange_cols = df.iloc[1, 2:5].tolist()

    df = df.iloc[:, :5]
    df.columns = ["section", "year"] + exchange_cols

    current_section = None
    rows = []

    value_map = {
        "ANNUAL AVERAGES": "Average",
        "ANNUAL HIGHS": "High",
        "ANNUAL LOWS": "Low"
    }

    for _, r in df.iterrows():

        if r["section"] in value_map:
            current_section = value_map[r["section"]]
            continue

        if pd.notna(r["year"]) and current_section:
            year = int(r["year"])

            for exch in exchange_cols:
                price = r[exch]

                if pd.notna(price):
                    rows.append({
                        "Year": year,
                        "Exchange_type": exch,
                        "Value_type": current_section,
                        "Value": float(price)
                    })
    df  = pd.DataFrame(rows)

    return df


def clean_stock(df_raw):

    df = df_raw.copy()

    # keep the label column and the year columns: the 2023 sheet ends with an
    # averages column, the 2025 sheet with its last year (2024)
    year_cols = [c for c in df.columns[1:] if re.match(r"^\d{4}$", str(c))]
    df = df[[df.columns[0]] + year_cols]

    #Lets start with stock type = Exchange
    # includ in th thr row SHFE thats the first part
    
    shfeidx = df[df.iloc[:, 0].str.contains("SHFE", na=False)].index[0]
    lmeidx = df[df.iloc[:, 0].str.contains("LME", na=False)].index[0]


    ex = df.iloc[lmeidx+1:shfeidx+1, :].copy()
    #rename first column in type_help
    ex = ex.rename(columns={ex.columns[0]: "Type"})
    ex["Region"] = ex["Type"].str.strip()
    ex["Region"] = ex["Region"].replace(EXCHANGE_REGIONS)
    ex["Stock_type"] = "Exchanges"
    #in type col replace all country names with lme
    ex["Type"] = ex["Type"].where(ex["Type"].str.contains(r"COMEX|SHFE", na=False),
                                  other="LME")
    
    # long ex with it cols type region
    ex_long = ex.melt(id_vars=["Type", "Region", "Stock_type"], var_name="Year",
                      value_name="Value")
    ex_long["Unit"] = "kt"
    ex_long["Year"] = ex_long["Year"].astype(int)
    ex_long["Value"] = ex_long["Value"].astype(float)
    # ==== PMC ====

    # the second is from shfe (not included) to REFINED STOCK SUMMARY
    refidx = df[df.iloc[:, 0].str.contains("REFINED STOCK SUMMARY", na=False)].index[0]
    pmc = df.iloc[shfeidx+2:refidx, :].copy()
    #rename first col to type
    pmc = pmc.rename(columns={pmc.columns[0]: "Type"})
    # the region is the whole label before its type, its total or its footnote:
    # the first word of 'South Africa (producers) 1/' is not a region
    pmc["Region"] = (pmc["Type"].str.replace(r"\s*\(.*$", "", regex=True)
                                .str.replace(r"\s+Total\b.*$", "", regex=True)
                                .str.replace(r"\s+\d+/.*$", "", regex=True)
                                .str.strip())
    # type is everything that is in brackets ()
    pmc["Type"] = pmc["Type"].str.extract(r"\((.*?)\)", expand=False).str.strip()

    # replace nan, 'only total data since 2021'  with total
    pmc["Type"] = pmc["Type"].replace({np.nan: "Total",
                                       "only total data since 2021": "Total"})
    # tall letters for all type instaces
    pmc["Type"] = pmc["Type"].str.title()
    pmc["Stock_type"] = "PMC"    

    #melt id cols type region stock type
    pmc_long = pmc.melt(id_vars=["Type", "Region", "Stock_type"], var_name="Year",
                        value_name="Value")
    pmc_long["Unit"] = "kt"
    pmc_long["Year"] = pmc_long["Year"].astype(int)
    pmc_long["Value"] = pmc_long["Value"].astype(float)

     #concat ex and pmc
    df = pd.concat([ex_long, pmc_long], ignore_index=True)


    return df


def clean_flows(sheet):
    """Parse and clean a raw flows sheet into a tidy long-format table.

    Parameters
    ----------
    sheet : the ``yearbook_common.Sheet`` to clean.

    Returns
    -------
    DataFrame with Region, Type, Year, Value, Process, Supply_Use, Unit.
    """
    df = sheet.df.copy()

    # the SX-EW and the use sheets print no type column: every row is cathode
    if sheet.process == "SXEW" or (sheet.process == "Semi" and sheet.flow_type == "Use"):
        df["Type"] = "Cathode"

    df = drop_unnamed_columns(cut_at_footer(df, "Source:"))

    # the row under the header holds the units
    df = df.iloc[1:, :].copy()
    df = df.rename(columns=sheet.columns)

    df = drop_aggregate_rows(df, AGGREGATE_ROWS)
    df = df[df["Region"].notna()]

    # "Not" rows go; a Total row goes later, where a specific type exists
    df = df[~df["Type"].astype(str).str.contains("Not", na=False)]

    # a merged region cell labels the rows above it
    df["Region"] = df["Region"].replace("", np.nan).bfill()

    df = df.melt(id_vars=["Region", "Type"], var_name="Year", value_name="Value")

    df["Process"] = sheet.process
    df["Unit"] = "kt"
    df["Supply_Use"] = sheet.flow_type

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")

    df["Region"] = df["Region"].str.strip()
    df["Type"] = df["Type"].astype(str).str.strip()

    # Zeros stay: a later yearbook's revision to zero must supersede an older vintage's
    # value in icsg_comb, which drops zeros after its dedup.
    df = df[df["Value"].notna()]

    df = drop_redundant_totals(df)

    df["Region"] = df["Region"].replace(YEARBOOK_LABELS)

    return df.reset_index(drop=True)
