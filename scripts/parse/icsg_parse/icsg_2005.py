"""icsg_2005.py
============
ICSG 2005 yearbook (``ICSG 2005 Statisctial Yearbook.xlsx``, the file name carries the
typo): sheet-to-table parser.

``read_yearbook(path)`` reads the workbook and returns its flows, stocks and prices as a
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

from icsg_labels import YEARBOOK_LABELS
from pysuto.logging import get_logger
from yearbook_common import (FLOW_TYPE_RENAME, Sheet, VintageTables, checks_stocks,
                             clean_copper_price_table, clean_exchange_stocks,
                             clean_pmc_stocks, cut_at_footer, drop_aggregate_rows,
                             drop_redundant_totals, drop_unnamed_columns, numeric_values,
                             promote_year_row)

logger = get_logger(__name__)

# One sheet -> (data type, process, supply/use). The sheets of one process are the halves
# of its table (the printed table runs over two or three workbook sheets).
SHEETS = {
    "Semi_supply_1": ("Flow", "Semi", "Supply"),
    "Semi_supply_2": ("Flow", "Semi", "Supply"),
    "Table 25": ("Stock", "PMC", None),
    "sheet80": ("Stock", "Exchange", None),
    "Table 26": ("Price", None, None),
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
}

# The sheets that print no type column: every row is cathode.
USE_SHEETS = ["Semi_use_1", "Semi_use_2", "SXEW"]

# The region cells of these rows are no country: the world, a total or a group.
AGGREGATE_ROWS = r"\b(TOTALS?|WORLD|Other|OthOtheersrs|EUROPEAN|EU|By)\b"

# The workbook breaks a type cell with a carriage return (_x000d_) in places and prints a
# type twice in others: each spelling is the type it names.
FLOW_TYPE_RENAME_2005 = {
    **FLOW_TYPE_RENAME,
    "Copper_x000d_\nCu Alloy":                "Copper\nCu Alloy",
    "Copper_x000d_\nNot Specif.":             "Copper\nNot Specified",
    "Concentrates_x000d_\nSX-EW":             "Concentrates\nSX-EW",
    "Primary_x000d_":                         "Primary",
    "Low-grade_x000d_":                       "Low-grade",
    "Copper Cu Alloy_x000d_\nNot Specif.":    "Copper\nCu Alloy\nNot Specified",
    "Primary_x000d_\nSecondary":              "Primary\nSecondary",
    "Low-grade_x000d_\nElectrowon":           "Low-grade\nElectrowon",
    "Electrowon_x000d_\nPrimary":             "Electrowon\nPrimary",
}

# The header row of a sheet, counted from the top: the column header is the first row of
# every sheet but the SX-EW one, which has one title line above it.
HEADER_ROW = 0
HEADER_ROW_SXEW = 1

# The exchange sheet is read with HEADER_ROW: its years sit in its second row, and its
# data start at its fourth (two title lines and the year row come first).
EXCHANGE_YEAR_ROW = 1
EXCHANGE_FIRST_DATA_ROW = 3

# The labels the workbook gives the first columns, as the table's own names; the
# workbook breaks a header cell in several ways, so one name has many spellings.
COLUMN_NAMES = {
    "COUNTRY": "Region",
    "Source": "Type",
    "Feed": "Type",
    "Semis": "Type",
    "Semis-": "Type",
    "Source_x000d_\n1/": "Type",
    "Feed Type": "Type",
    "Feed Source  1/": "Type",
    "Semis- Type": "Type",
    "Semis Tye": "Type",
}

# Price column -> (exchange, unit), in the order the workbook prints the columns.
PRICE_COLUMNS = {
    "Price_1": ("LME Cash", "$/metric tonne"),
    "Price_2": ("LME Cash", "Cents/pound"),
    "Price_3": ("COMEX", "$/metric tonne"),
    "Price_4": ("COMEX", "Cents/pound"),
    "Price_5": ("US Producer", "Cents/pound"),
}

# A producer-stock cell can hold "Region (type)" entries one after the other: the cell is
# cut at a line break and where a bracket closes and a new region follows on the same
# line, as in Korea's "... (producers) Korean Rep. (merchants) ..." cell.
PMC_CELL_SPLIT = r"_x000d_\n|(?<=\))\s+(?=[A-Za-z])"


def sxew_region_years(df_sxew):
    """(Region, Year) pairs the yearbook's SX-EW table reports output for."""
    return set(zip(df_sxew["Region"], df_sxew["Year"].astype(int)))


def _cell_types(types, n_values, region, col, sxew):
    """
    The types one cell's values belong to, in order.

    A merged cell lists every source type its country reports in some year, but
    holds values only for the types of that year. Where it holds fewer values
    than types and the yearbook's own SX-EW table reports no output for the
    region-year, the cell's Electrowon type has none: its values are the other
    types'. Russia's refinery cell reads 'Electrowon Primary Secondary' over
    '500.0 / 50.0' in 1995, a year of no Russian SX-EW, and a positional pairing
    booked its primary refined output as electrowon and its secondary as primary.
    """
    if sxew is None or n_values >= len(types) or "Electrowon" not in types:
        return types
    name = str(region).strip()
    year = re.search(r"\d{4}", str(col))
    if year is None or (YEARBOOK_LABELS.get(name, name), int(year.group())) in sxew:
        return types
    return [t for t in types if t != "Electrowon"]


def clean_flows(sheet, sxew=None):
    """Parse and clean a raw ICSG flows sheet into a tidy long-format table.

    A Total row is dropped only where its region-year has another type with a nonzero
    value; otherwise the Total stays.

    Parameters
    ----------
    sheet : the ``yearbook_common.Sheet`` to clean.
    sxew : the (Region, Year) pairs of the SX-EW table (``sxew_region_years``); a cell
        with fewer values than types drops its Electrowon type outside them
        (``_cell_types``).

    Returns
    -------
    DataFrame with Region, Type, Year, Value, Process, Supply_Use, Unit.
    """
    df = sheet.df.copy()

    # Use sheets and the SX-EW sheet print no type column: every row is cathode.
    if sheet.name in USE_SHEETS:
        df["Semis- Type"] = "Cathode"

    df = cut_at_footer(drop_unnamed_columns(df), "Source|ICSG")
    df = df.rename(columns=sheet.columns)

    if "Type" not in df.columns or "Region" not in df.columns:
        raise ValueError(f"Missing 'Type' or 'Region' column after renaming in sheet "
                         f"{sheet.name}; available columns: {df.columns.tolist()}")

    df = drop_aggregate_rows(df, AGGREGATE_ROWS)
    df = df[df["Region"].notna()]

    # a merged region cell labels the rows above it; a footnote marker ("1/") goes
    df["Region"] = df["Region"].bfill()
    df["Region"] = df["Region"].str.replace(r"(\d+/)+\s*", "", regex=True)

    df["Type"] = df["Type"].replace(FLOW_TYPE_RENAME_2005)

    # A type cell can hold several types on separate lines, and each value cell as many
    # values: one row per type, the values paired with the types by position.
    df["Type"] = df["Type"].astype(str).str.split(r"\n")

    value_cols = df.columns.difference(["Region", "Type"])

    exploded_rows = []

    for _, row in df.iterrows():
        types = row["Type"]  # list of types, e.g. ["Copper", "Cu Alloy"]
        if not isinstance(types, list):
            types = [types]

        new_rows = {t: {"Region": row["Region"], "Type": t} for t in types}
        for col in value_cols:
            val = str(row[col])
            val_list = [v.strip() for v in val.replace("_x000d_\n", "\n").split("\n")]
            cell_types = _cell_types(types, len(val_list), row["Region"], col, sxew)
            # pad with NaN if fewer values than types
            val_list += [np.nan] * (len(cell_types) - len(val_list))
            for t in types:
                new_rows[t][col] = np.nan
            for t, v in zip(cell_types, val_list):
                new_rows[t][col] = v
        exploded_rows.extend(new_rows.values())

    df = pd.DataFrame(exploded_rows)

    df = df.melt(id_vars=["Region", "Type"], var_name="Year", value_name="Value")

    df["Value"] = numeric_values(df["Value"])
    df["Year"] = pd.to_numeric(df["Year"].astype(str).str.extract(r"(\d{4})")[0],
                               errors="coerce")

    if sheet.process in ["Mining", "Smelting", "Refining"]:
        df["Type"] = df["Type"].replace({"Electrowon": "SX-EW"})

    df["Process"] = sheet.process
    df["Supply_Use"] = sheet.flow_type
    df["Unit"] = "kt"

    # this layout drops zeros at the read; the 2014 and 2023 layouts keep them
    df = df[df["Value"].notna() & (df["Value"] != 0)]

    df["Region"] = df["Region"].str.strip()
    df["Type"] = df["Type"].astype(str).str.strip()

    df["Region"] = df["Region"].replace(YEARBOOK_LABELS)

    df = drop_redundant_totals(df)

    df["Type"] = df["Type"].replace({"Not Specified": "Not Specif."})

    logger.debug(f"Unique types after cleaning in sheet {sheet.name}: "
                 f"{df['Type'].unique()}")
    logger.debug(f"Unique regions after cleaning in sheet {sheet.name}: "
                 f"{df['Region'].unique()}")
    return df.reset_index(drop=True)


def read_yearbook(path):
    """The 2005 yearbook workbook at ``path`` -> a ``VintageTables``.

    The SX-EW sheet is read first: it tells ``clean_flows`` which merged refinery cells
    hold an electrowon value (``_cell_types``). The U.S. producer stock level is read
    as printed: the workbook holds no cell that needs a repair (the 2014 workbook prints
    that row with superimposed digits, and its parser derives the level instead).

    Parameters
    ----------
    path : the ``ICSG 2005 Statisctial Yearbook.xlsx`` workbook.

    Returns
    -------
    VintageTables with ``flows`` (the twelve flow sheets), ``stocks`` (the producer,
    merchant and consumer sheet plus the exchange sheet) and ``prices``.
    """
    sxew = sxew_region_years(clean_flows(Sheet(
        pd.read_excel(path, sheet_name="SXEW", header=HEADER_ROW_SXEW),
        "SXEW", "SXEW", "Supply", COLUMN_NAMES)))

    flows, stocks, prices = [], [], []
    for sheet, (dtype, process, flow_type) in SHEETS.items():
        logger.debug(f"Processing sheet: {sheet} with data type: {dtype}, "
                     f"process: {process}, flow type: {flow_type}")
        header = HEADER_ROW_SXEW if sheet == "SXEW" else HEADER_ROW
        df_init = pd.read_excel(path, sheet_name=sheet, header=header)

        if dtype == "Flow":
            flows.append(clean_flows(Sheet(df_init, sheet, process, flow_type,
                                           COLUMN_NAMES), sxew=sxew))
        elif dtype == "Price":
            prices.append(clean_copper_price_table(df_init, PRICE_COLUMNS))
        else:
            if process == "PMC":
                # No repair of the U.S. producer level: this workbook prints 12.1 and
                # 10.3 for 2003 and 2004, and no cell holds the superimposed digits
                # (1212.99) that the 2014 workbook prints.
                stock = clean_pmc_stocks(df_init, split_cell=PMC_CELL_SPLIT)
            else:
                stock = clean_exchange_stocks(promote_year_row(
                    df_init, EXCHANGE_YEAR_ROW, EXCHANGE_FIRST_DATA_ROW))
            checks_stocks(stock)
            stocks.append(stock)

    return VintageTables(pd.concat(flows, ignore_index=True),
                         pd.concat(stocks, ignore_index=True),
                         pd.concat(prices, ignore_index=True))
