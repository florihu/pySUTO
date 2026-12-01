"""icsg_yearbooks.py
==================
The ICSG yearbooks -> the combined flows table, in memory.

``parse_yearbooks(yearbook_dir)`` reads every yearbook of ``YEARBOOKS``, combines the
vintages (``icsg_comb.py``) and adds the net additions to stock (``process_icsg.py``). It
returns the table ``icsg_clean.clean_icsg_flows`` takes and the files it read with their
sha256, so a run records which yearbooks it parsed. No file is written: the registered
artefact is ``icsg_flows_clean.csv`` of ``icsg_clean.py``.

A new yearbook is one row of ``YEARBOOKS``; a layout no reader handles also needs a
``read_yearbook(path) -> VintageTables`` of its own, as ``icsg_2005.py`` has.

Run by hand through ``python scripts/parse/icsg_parse/icsg_clean.py --baci-version N``.
"""
from __future__ import annotations

import hashlib
import os
from typing import Callable, Dict, NamedTuple

import pandas as pd

import icsg_2005
import icsg_2014
import icsg_2023f
from icsg_comb import combine_vintages
from process_icsg import add_net_additions
from yearbook_common import VintageTables


class Yearbook(NamedTuple):
    """One yearbook: its vintage (the year of the edition), its workbook and its reader."""
    vintage:  int
    filename: str
    read:     Callable[[str], VintageTables]


# The 2005 workbook's file name carries a typo of the file as it was stored.
YEARBOOKS = (
    Yearbook(2005, "ICSG 2005 Statisctial Yearbook.xlsx", icsg_2005.read_yearbook),
    Yearbook(2014, "ICSG 2014 Statistical Yearbook.xlsx", icsg_2014.read_yearbook),
    Yearbook(2023, "ICSG 2023 Statistical Yearbook.xlsx", icsg_2023f.read_yearbook),
    Yearbook(2025, "ICSG 2025 Statistical Yearbook.xlsx", icsg_2023f.read_yearbook),
)


class IcsgParse(NamedTuple):
    """The result of ``parse_yearbooks``.

    ``flows``     the combined flows with the net additions to stock: the ``raw`` table of
                  ``icsg_clean.clean_icsg_flows``.
    ``nas``       the net additions to stock alone, in the flows schema.
    ``stocks``    the stock levels of every vintage.
    ``prices``    the price table (no stage reads it).
    ``yearbooks`` ``{vintage: {"file": name, "sha256": hex}}`` of every workbook read.
    """
    flows:     pd.DataFrame
    nas:       pd.DataFrame
    stocks:    pd.DataFrame
    prices:    pd.DataFrame
    yearbooks: Dict[int, Dict[str, str]]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_yearbooks(yearbook_dir, yearbooks=YEARBOOKS) -> IcsgParse:
    """Read the yearbooks in ``yearbook_dir`` and return the combined flows.

    Parameters
    ----------
    yearbook_dir : directory holding the workbooks of ``yearbooks`` (the raw ICSG
        yearbooks, ``data/input/raw/ICSG_Yearbooks`` in the copper application).
    yearbooks : the ``Yearbook`` rows to read, default ``YEARBOOKS``.

    Returns
    -------
    IcsgParse.

    Raises
    ------
    FileNotFoundError
        If a workbook of ``yearbooks`` is not in ``yearbook_dir``.
    """
    tables, read = {}, {}
    for book in yearbooks:
        path = os.path.join(str(yearbook_dir), book.filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"ICSG {book.vintage} yearbook: {path} is missing")
        tables[book.vintage] = book.read(path)
        read[book.vintage] = {"file": book.filename, "sha256": _sha256(path)}

    stocks, flows, prices = combine_vintages(tables)
    flows, nas = add_net_additions(flows, stocks)
    return IcsgParse(flows, nas, stocks, prices, read)
