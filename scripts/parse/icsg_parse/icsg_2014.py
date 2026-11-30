"""icsg_2014.py
============
ICSG 2014 yearbook (``ICSG 2014 Statistical Yearbook.xlsx``): sheet-to-table parser.

``read_yearbook(path)`` reads the workbook and returns its flows, stocks and prices as a
``VintageTables`` in memory; ``icsg_yearbooks.parse_yearbooks`` combines the vintages and
``icsg_clean.py`` writes the registered table. Nothing is written here.

Values are kt Cu: the parse stamps ``Unit = 'kt'`` and the icsg feed's ``valuation_map``
reads it as CC (contained copper), not gross mass.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from icsg_labels import YEARBOOK_LABELS
from pysuto.logging import get_logger
from yearbook_common import (VintageTables, checks_stocks, clean_copper_price_table,
                             clean_exchange_stocks, clean_pmc_stocks)

logger = get_logger(__name__)

# One sheet -> (data type, process, supply/use). The sheets of one process are the halves
# of its table (the printed table runs over two or three workbook sheets).
SHEETS = {
    'Semi_supply_1': ('Flow', 'Semi', 'Supply'),
    'Semi_supply_2': ('Flow', 'Semi', 'Supply'),
    'Mining_1': ('Flow', 'Mining', 'Supply'),
    'Mining_2': ('Flow', 'Mining', 'Supply'),
    'Smelting_1': ('Flow', 'Smelting', 'Supply'),
    'Smelting_2': ('Flow', 'Smelting', 'Supply'),
    'Refining_1': ('Flow', 'Refining', 'Supply'),
    'Refining_2': ('Flow', 'Refining', 'Supply'),
    'Refining_3': ('Flow', 'Refining', 'Supply'),
    'SXEW': ('Flow', 'SXEW', 'Supply'),
    'Semi_use_1': ('Flow', 'Semi', 'Use'),
    'Semi_use_2': ('Flow', 'Semi', 'Use'),
    'Sheet28': ('Stock', 'PMC', None),
    'sheet83': ('Stock', 'Exchange', None),
    'Sheet29': ('Prices', None, None),
}

# The header row of a sheet, counted from the top: two title lines sit above the column
# header of every sheet, and the SX-EW sheet has a third one.
HEADER_ROW = 2
HEADER_ROW_SXEW = 3

# The labels the workbook gives the first columns, as the table's own names.
COLUMN_NAMES = {
    'COUNTRY': 'Region',
    'Source': 'Type',
    'Feed': 'Type',
    'Semis': 'Type',
    'Semis-': 'Type',
}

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


def clean_flows(df_init, sheet, process, flow_type, rename_dict):
    """
    Parse and clean a raw ICSG flows sheet into a tidy long-format DataFrame.

    Parameters
    ----------
    df_init     : raw DataFrame from Excel sheet
    sheet       : sheet name (e.g. 'Semi_use_1', 'SXEW')
    process     : e.g. 'Mining', 'Smelting', 'Refining'
    flow_type   : 'Supply' or 'Use'
    rename_dict : column rename dict passed in from caller
    """

    df = df_init.copy()

    # ── 1. sheet-level type overrides ─────────────────────────────────────────
    if sheet in ['Semi_use_1', 'Semi_use_2', 'SXEW']:
        df['Type'] = 'Cathode'

    # ── 2. strip unnamed columns ──────────────────────────────────────────────
    df.columns = df.columns.astype(str)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # ── 3. truncate at source / footer row ────────────────────────────────────
    source_rows = df[df.iloc[:, 0].astype(str).str.contains('Source|ICSG', na=False)]
    if not source_rows.empty:
        df = df.iloc[:source_rows.index[0]].copy()

    # ── 4. clean column names ─────────────────────────────────────────────────
    # strip trailing _YYYY suffixes introduced by openpyxl on duplicate headers
    cols_old = df.columns
    cols_new = cols_old.str.split('_').str[0]
    df = df.rename(columns=dict(zip(cols_old, cols_new)))
    df = df.rename(columns=rename_dict)

    # ── 5. fill region (labels sit inside a block, not at its top) ────────────
    # In the mine table a country with two source types occupies three rows and
    # its name is typed on the MIDDLE one:
    #     (blank)     Concentrates   795.8
    #     Australia   SX-EW           58.3
    #     (blank)     Total          854.1
    # so bfill reaches the right label from the Concentrates row but carries the
    # Total row onto the NEXT country.  A Total row closes its own block, so it
    # takes the label at or above it instead (ADR 0035).
    #
    # This must run BEFORE the aggregate rows are dropped: the sheet's own
    # WORLD / TOTALS block is shaped the same way, and with its labels already
    # removed its grand total would attach to whichever country stood above it.
    region = df['Region'].replace('', np.nan)
    is_total = df['Type'].astype(str).str.strip().str.lower().isin(('total',
                                                                   'totall'))
    df['Region'] = region.ffill().where(is_total, region.bfill())

    # ── 6. drop aggregated / regional total rows ──────────────────────────────
    AGG_PATTERN = r'\b(TOTALS?|WORLD|Other|EUROPEAN|EU|By|Totall)\b'
    df = df[~df['Region'].astype(str).str.contains(AGG_PATTERN, case=False, na=False)]

    # ── 7. normalise Type labels ──────────────────────────────────────────────
    FLOW_RENAME = {
        'SSecondary':                           'Secondary',
        'Primaryy':                             'Primary',
        'Primary Secondary':                    'Primary\nSecondary',
        'Electrowon Primary':                   'Electrowon\nPrimary',
        'Electrowon Primary Secondary':         'Electrowon\nPrimary\nSecondary',
        'Electrowon\nPrimary Secondary':        'Electrowon\nPrimary\nSecondary',
        'Electrowon Primary\nSecondary':        'Electrowon\nPrimary\nSecondary',
        'Electrowon_x000d_\nPrimary Secondary': 'Electrowon\nPrimary\nSecondary',
        'Electrowon Primary_x000d_\nSecondary': 'Electrowon\nPrimary\nSecondary',
        'Totall':                               'Total',
    }
    df['Type'] = df['Type'].replace(FLOW_RENAME)

    if process in ['Mining', 'Smelting', 'Refining']:
        df['Type'] = df['Type'].replace({'Electrowon': 'SX-EW'})

    # ── 8. hard-remove rows that are never useful ─────────────────────────────
    # 'Not' labels and stray numeric values bleed in from world-total rows
    df = df[~df['Type'].astype(str).str.contains(r'\bNot\b', case=False, na=False)]
    df = df[~df['Type'].astype(str).str.match(r'^\s*[\d,\.]+\s*$')]

    # ── 9. melt to long format ────────────────────────────────────────────────
    df = df.melt(id_vars=['Region', 'Type'], var_name='Year', value_name='Value')

    # ── 10. explode multi-line Type / Value cells ─────────────────────────────
    # some cells encode two types separated by \n or _x000d_\n
    SPLIT_RE = r'_x000d_\n|\n'

    df['Type']  = df['Type'].astype(str).str.split(SPLIT_RE)
    df['Value'] = df['Value'].astype(str).str.split(SPLIT_RE)

    # pad Value lists to match Type list length so explode stays aligned
    df['Value'] = df.apply(
        lambda r: r['Value'] + [np.nan] * (len(r['Type']) - len(r['Value'])),
        axis=1
    )
    df = df.explode(['Type', 'Value'], ignore_index=True)

    # ── 11. clean values ──────────────────────────────────────────────────────
    df['Value'] = (
        df['Value']
        .replace('', np.nan)
        .astype(str)
        .str.replace(',', '', regex=False)
        .pipe(pd.to_numeric, errors='coerce')
    )

    # ── 12. clean year ────────────────────────────────────────────────────────
    df['Year'] = (
        df['Year'].astype(str)
        .str.split('\n').str[0]
        .pipe(pd.to_numeric, errors='coerce')
    )

    # ── 13. strip whitespace ──────────────────────────────────────────────────
    df['Region'] = df['Region'].str.strip()
    df['Type']   = df['Type'].str.strip()

    # ── 14. drop Total rows if another type WITH a value exists ──────────────────

    total_mask = df['Type'].str.contains(r'\bTotal\b', case=False, na=False)

    has_specific_value = (
        (~total_mask) & df['Value'].notna() & (df['Value'] != 0)
    ).groupby([df['Region'], df['Year']]).transform('any')

    df = df[~(total_mask & has_specific_value)].reset_index(drop=True)

    # ── 15. rename regions ────────────────────────────────────────────────────
    df['Region'] = df['Region'].replace(YEARBOOK_LABELS)

    # ── 16. drop nulls ────────────────────────────────────────────────────────
    # Zeros are kept: a later yearbook's revision to zero must supersede this
    # vintage's value in icsg_comb, which drops them after its dedup (#111).
    df = df[df['Region'].notna()]
    df = df[df['Value'].notna()]

    # ── 17. attach metadata ───────────────────────────────────────────────────
    df['Process']    = process
    df['Supply_Use'] = flow_type
    df['Unit']       = 'kt'

    # ── 18. sanity check ──────────────────────────────────────────────────────
    if df['Value'].max() > 100_000:
        logger.warning(
            f"Max value {df['Value'].max():,.0f} kt looks suspiciously high "
            f"— possible parsing error in sheet '{sheet}'."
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
        header = HEADER_ROW_SXEW if sheet == 'SXEW' else HEADER_ROW
        df_init = pd.read_excel(path, sheet_name=sheet, header=header)

        if dtype == 'Flow':
            flows.append(clean_flows(df_init, sheet, process, flow_type, COLUMN_NAMES))
        elif dtype == 'Prices':
            prices.append(clean_copper_price_table(df_init, PRICE_COLUMNS))
        else:
            if process == 'PMC':
                stock = clean_pmc_stocks(df_init, us_producers_from_total=True)
            else:
                stock = clean_exchange_stocks(df_init)
            checks_stocks(stock)
            stocks.append(stock)

    return VintageTables(pd.concat(flows, ignore_index=True),
                         pd.concat(stocks, ignore_index=True),
                         pd.concat(prices, ignore_index=True))
