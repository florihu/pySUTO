"""icsg_2014.py
============
ICSG 2014 yearbook (``ICSG 2014 Statistical Yearbook.xlsx``): sheet-to-table parser.

``read_yearbook(path)`` reads the workbook and returns its flows, stocks and prices as a
``VintageTables`` in memory; ``icsg_yearbooks.parse_yearbooks`` combines the vintages and
``icsg_clean.py`` writes the registered table. Nothing is written here.

Run it through ``icsg_clean.py --baci-version N`` (the entry is
``icsg_yearbooks.parse_yearbooks``, which lists this reader in ``YEARBOOKS``).

Values are kt Cu: the parse stamps ``Unit = 'kt'`` and the icsg feed's ``valuation_map``
reads it as CC (contained copper), not gross mass.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from icsg_labels import YEARBOOK_LABELS
from pysuto.logging import get_logger
from yearbook_common import (FLOW_TYPE_RENAME, Sheet, VintageTables, checks_stocks,
                             clean_copper_price_table, clean_exchange_stocks,
                             clean_pmc_stocks, cut_at_footer, drop_aggregate_rows,
                             drop_redundant_totals, drop_unnamed_columns, numeric_values)

logger = get_logger(__name__)

# One sheet -> (data type, process, supply/use). The sheets of one process are the halves
# of its table (the printed table runs over two or three workbook sheets).
SHEETS = {
    "Semi_supply_1": ("Flow", "Semi", "Supply"),
    "Semi_supply_2": ("Flow", "Semi", "Supply"),
    "Mining_1": ("Flow", "Mining", "Supply"),
    "Mining_2": ("Flow", "Mining", "Supply"),
    "Smelting_1": ("Flow", "Smelting", "Supply"),
    "Smelting_2": ("Flow", "Smelting", "Supply"),
    "Refining_1": ("Flow", "Refining", "Supply"),
    "Refining_2": ("Flow", "Refining", "Supply"),
    "Refining_3": ("Flow", "Refining", "Supply"),
    "SXEW": ("Flow", "SXEW", "Supply"),
    "Semi_use_1": ("Flow", "Semi", "Use"),
    "Semi_use_2": ("Flow", "Semi", "Use"),
    "Sheet28": ("Stock", "PMC", None),
    "sheet83": ("Stock", "Exchange", None),
    "Sheet29": ("Prices", None, None),
}

# The header row of a sheet, counted from the top: two title lines sit above the column
# header of every sheet, and the SX-EW sheet has a third one.
HEADER_ROW = 2
HEADER_ROW_SXEW = 3

# The labels the workbook gives the first columns, as the table's own names.
COLUMN_NAMES = {
    "COUNTRY": "Region",
    "Source": "Type",
    "Feed": "Type",
    "Semis": "Type",
    "Semis-": "Type",
}

# The sheets that print no type column: every row is cathode.
USE_SHEETS = ["Semi_use_1", "Semi_use_2", "SXEW"]

# The region cells of these rows are no country: the world, a total or a group.
AGGREGATE_ROWS = r"\b(TOTALS?|WORLD|Other|EUROPEAN|EU|By|Totall)\b"

# The workbook misprints one total's label.
FLOW_TYPE_RENAME_2014 = {**FLOW_TYPE_RENAME, "Totall": "Total"}

# Price column -> (exchange, unit), in the order the workbook prints the columns.
PRICE_COLUMNS = {
    "Price_1": ("LME Cash",    "$/metric tonne"),
    "Price_2": ("LME Cash",    "Cents/pound"),
    "Price_3": ("COMEX",       "$/metric tonne"),
    "Price_4": ("COMEX",       "Cents/pound"),
    "Price_5": ("US Producer", "Cents/pound"),
    "Price_6": ("SHFE",        "Yuan/metric tonne"),
    "Price_7": ("SHFE",        "$/metric tonne"),
}


def clean_flows(sheet):
    """Parse and clean a raw ICSG flows sheet into a tidy long-format table.

    Parameters
    ----------
    sheet : the ``yearbook_common.Sheet`` to clean.

    Returns
    -------
    DataFrame with Region, Type, Year, Value, Process, Supply_Use, Unit.
    """
    df = sheet.df.copy()

    # Use sheets and the SX-EW sheet print no type column: every row is cathode.
    if sheet.name in USE_SHEETS:
        df["Type"] = "Cathode"

    df = cut_at_footer(drop_unnamed_columns(df), "Source|ICSG")

    # openpyxl suffixes the repeated header cells with _YYYY: strip the suffix
    cols_old = df.columns
    cols_new = cols_old.str.split("_").str[0]
    df = df.rename(columns=dict(zip(cols_old, cols_new)))
    df = df.rename(columns=sheet.columns)

    # The region label sits inside a block, not at its top. In the mine table a country
    # with two source types occupies three rows and its name is typed on the MIDDLE one:
    #     (blank)     Concentrates   795.8
    #     Australia   SX-EW           58.3
    #     (blank)     Total          854.1
    # so bfill reaches the right label from the Concentrates row but carries the Total
    # row onto the NEXT country. A Total row closes its own block, so it takes the label
    # at or above it instead (ADR 0035).
    #
    # This runs BEFORE the aggregate rows are dropped: the sheet's own WORLD / TOTALS
    # block is shaped the same way, and with its labels already removed its grand total
    # would attach to whichever country stood above it.
    region = df["Region"].replace("", np.nan)
    is_total = df["Type"].astype(str).str.strip().str.lower().isin(("total", "totall"))
    df["Region"] = region.ffill().where(is_total, region.bfill())

    df = drop_aggregate_rows(df, AGGREGATE_ROWS)

    df["Type"] = df["Type"].replace(FLOW_TYPE_RENAME_2014)

    if sheet.process in ["Mining", "Smelting", "Refining"]:
        df["Type"] = df["Type"].replace({"Electrowon": "SX-EW"})

    # "Not" labels and stray numbers bleed in from the world-total rows
    df = df[~df["Type"].astype(str).str.contains(r"\bNot\b", case=False, na=False)]
    df = df[~df["Type"].astype(str).str.match(r"^\s*[\d,\.]+\s*$")]

    df = df.melt(id_vars=["Region", "Type"], var_name="Year", value_name="Value")

    # Some cells hold two types, separated by a line break: Type and Value split together
    split_re = r"_x000d_\n|\n"

    # map(str), not astype(str): a missing cell becomes the text "nan" on every pandas
    # line, where the pandas 3 string dtype would keep it missing and the split would
    # return no list
    df["Type"]  = df["Type"].map(str).str.split(split_re)
    df["Value"] = df["Value"].map(str).str.split(split_re)

    # pad the Value lists to the Type lists so the explode stays aligned
    df["Value"] = df.apply(
        lambda r: r["Value"] + [np.nan] * (len(r["Type"]) - len(r["Value"])),
        axis=1
    )
    df = df.explode(["Type", "Value"], ignore_index=True)

    df["Value"] = numeric_values(df["Value"])
    df["Year"] = pd.to_numeric(df["Year"].astype(str).str.split("\n").str[0],
                               errors="coerce")

    df["Region"] = df["Region"].str.strip()
    df["Type"]   = df["Type"].str.strip()

    df = drop_redundant_totals(df).reset_index(drop=True)

    df["Region"] = df["Region"].replace(YEARBOOK_LABELS)

    # Zeros stay: a later yearbook's revision to zero must supersede this vintage's value
    # in icsg_comb, which drops zeros after its dedup.
    df = df[df["Region"].notna()]
    df = df[df["Value"].notna()]

    df["Process"]    = sheet.process
    df["Supply_Use"] = sheet.flow_type
    df["Unit"]       = "kt"

    if df["Value"].max() > 100_000:
        logger.warning(
            f"Max value {df['Value'].max():,.0f} kt looks suspiciously high "
            f"- possible parsing error in sheet '{sheet.name}'."
        )

    return df


def read_yearbook(path):
    """The 2014 yearbook workbook at ``path`` -> a ``VintageTables``.

    Parameters
    ----------
    path : the ``ICSG 2014 Statistical Yearbook.xlsx`` workbook.

    Returns
    -------
    VintageTables with ``flows`` (the twelve flow sheets), ``stocks`` (the producer,
    merchant and consumer sheet plus the exchange sheet) and ``prices``.
    """
    flows, stocks, prices = [], [], []
    for sheet, (dtype, process, flow_type) in SHEETS.items():
        header = HEADER_ROW_SXEW if sheet == "SXEW" else HEADER_ROW
        df_init = pd.read_excel(path, sheet_name=sheet, header=header)

        if dtype == "Flow":
            flows.append(clean_flows(Sheet(df_init, sheet, process, flow_type,
                                           COLUMN_NAMES)))
        elif dtype == "Prices":
            prices.append(clean_copper_price_table(df_init, PRICE_COLUMNS))
        else:
            if process == "PMC":
                stock = clean_pmc_stocks(df_init, us_producers_from_total=True)
            else:
                stock = clean_exchange_stocks(df_init)
            checks_stocks(stock)
            stocks.append(stock)

    return VintageTables(pd.concat(flows, ignore_index=True),
                         pd.concat(stocks, ignore_index=True),
                         pd.concat(prices, ignore_index=True))
