"""test_icsg_parse_yearbooks.py
===========================
The ICSG parse end to end on synthetic yearbooks: ``parse_yearbooks`` reads one small workbook
of each of the three layouts (2005, 2014, 2023/2025) and returns the combined flows, the net
additions to stock and the files it read.

The workbooks hold a few rows each, laid out as the real ones are: the title rows above
the column header (the header-row offsets of each ``icsg_<layout>.py``), the footer
``Source: ICSG`` and the stock sheets with their promoted year row. A yearbook with another
layout moves a header row and fails here first.
"""
from __future__ import annotations

import hashlib
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "scripts", "parse", "icsg_parse"))
from icsg_yearbooks import YEARBOOKS, parse_yearbooks  # noqa: E402
import icsg_2005, icsg_2014, icsg_2023f  # noqa: E402,E401

YEARS = [2004, 2005]
NAN = np.nan


def _write(path, sheets):
    """One workbook: sheet name -> list of rows, written without a header or an index."""
    with pd.ExcelWriter(path) as w:
        for name, grid in sheets.items():
            pd.DataFrame(grid).to_excel(w, sheet_name=name, header=False, index=False)


def _flow_rows(vintage):
    """Region, source, then a value per year; Chile's mining cell carries its vintage."""
    return [["Chile 1/", "Concentrates", float(vintage), 110.0],
            ["U.S.", "Concentrates", 50.0, 60.0]]


# ---------------------------------------------------------------------------
# 2005 layout: the header is the first row, the SX-EW sheet's the second
# ---------------------------------------------------------------------------

def _book_2005(path):
    flow = [["COUNTRY", "Source"] + YEARS] + _flow_rows(2005) + [["Source: ICSG"]]
    semi = [["COUNTRY", "Semis- Type"] + YEARS, ["Benelux 3/", "Total", 7.0, 8.0],
            ["Source: ICSG"]]
    use = [["COUNTRY"] + YEARS, ["Chile", 1.0, 2.0], ["Source: ICSG"]]
    sheets = {"Semi_supply_1": semi, "Semi_supply_2": semi, "Semi_use_1": use,
              "Semi_use_2": use, "SXEW": [["title"], *use]}
    for name in ("Mining_1", "Mining_2", "Smelting_1", "Smelting_2",
                 "Refining_1", "Refining_2", "Refining_3"):
        sheets[name] = flow
    sheets["Table 25"] = [["TABLE 8B"],
                          ["STOCK TYPE AND COUNTRY"] + YEARS,
                          ["Chile (producers)", 10.0, 12.0],
                          ["Chile (consumers)", 1.0, 2.0],
                          ["TOTAL COUNTRY STOCKS", 11.0, 14.0]]
    sheets["sheet80"] = [["TABLE 8A"], ["Thousand metric tonnes"],
                         ["STOCK TYPE AND COUNTRY"] + YEARS, ["LONDON METAL EXCHANGE"],
                         ["Belgium", "0.000", "1,500"], ["COMEX", "5,000", "6,000"],
                         ["SHFE", "7,000", "8,000"], ["TOTAL EXCHANGES", "12,000", "15,500"]]
    sheets["Table 26"] = [["TABLE 9"], ["ANNUAL AVERAGES"], [2004, 1.0, 2.0, 3.0, 4.0, 5.0]]
    _write(path, sheets)


# ---------------------------------------------------------------------------
# 2014 layout: two title rows above the header, three above the SX-EW one
# ---------------------------------------------------------------------------

def _book_2014(path):
    title = [["title"], [NAN]]
    flow = title + [["COUNTRY", "Source"] + YEARS] + _flow_rows(2014) + [["Source: ICSG"]]
    semi = title + [["COUNTRY", "Semis-"] + YEARS, ["Benelux 3/", "Total", 7.0, 8.0],
                    ["Source: ICSG"]]
    use = title + [["COUNTRY"] + YEARS, ["Chile", 1.0, 2.0], ["Source: ICSG"]]
    sheets = {"Semi_supply_1": semi, "Semi_supply_2": semi, "Semi_use_1": use,
              "Semi_use_2": use, "SXEW": [["title"], *use]}
    for name in ("Mining_1", "Mining_2", "Smelting_1", "Smelting_2",
                 "Refining_1", "Refining_2", "Refining_3"):
        sheets[name] = flow
    sheets["Sheet28"] = title + [["Thousand metric tonnes", NAN, "a", "b"],
                                 ["STOCK TYPE AND", NAN] + YEARS,
                                 ["Chile (producers)", NAN, 10.0, 12.0],
                                 ["Chile (consumers)", NAN, 1.0, 2.0],
                                 ["TOTAL COUNTRY STOCKS", NAN, 11.0, 14.0]]
    sheets["sheet83"] = title + [["STOCK TYPE AND"] + YEARS, ["LONDON METAL EXCHANGE"],
                                 ["Belgium", 0.0, 1.5], ["COMEX", 5.0, 6.0],
                                 ["SHFE", 7.0, 8.0], ["TOTAL EXCHANGES", 12.0, 15.5]]
    sheets["Sheet29"] = title + [["Year", "a", "b", "c", "d", "e"], ["ANNUAL AVERAGES"],
                                 [2004, 1.0, 2.0, 3.0, 4.0, 5.0]]
    _write(path, sheets)


# ---------------------------------------------------------------------------
# 2023 / 2025 layout: two title rows above the header, a units row below it
# ---------------------------------------------------------------------------

def _book_2023f(path, vintage):
    title = [["title"], [NAN]]
    flow = (title + [["COUNTRY", "Source"] + YEARS, [NAN, NAN, "kt", "kt"]]
            + _flow_rows(vintage) + [["Source: ICSG"]])
    use = (title + [["COUNTRY"] + YEARS, [NAN, "kt", "kt"], ["Chile", 1.0, 2.0],
                    ["Source: ICSG"]])
    semi = (title + [["COUNTRY", "Semis"] + YEARS, [NAN, NAN, "kt", "kt"],
                     ["Benelux 3/", "Total", 7.0, 8.0], ["Source: ICSG"]])
    _write(path, {
        "3.Mine": flow, "4.Sml": flow, "5.Ref": flow, "6.SXEW": use, "7.Usage": use,
        "10.Semis": semi,
        "8.Stock": title + [["STOCK TYPE AND"] + YEARS, ["COUNTRY"],
                            ["METAL EXCHANGES"], ["LME"], ["Belgium", 0.5, 0.7],
                            ["COMEX", 80.0, 90.0], ["SHFE", 60.0, 70.0],
                            ["COUNTRY STOCKS"],
                            ["Chile (producers) 1/", 10.0, 12.0],
                            ["Chile (consumers) 1/", 1.0, 2.0],
                            ["REFINED STOCK SUMMARY"]],
        "9.Price": [["header"], [NAN], [NAN, NAN, "LME Grade A, Cash", "COMEX HG, 1st Pos.",
                                        "SHFE Cash"],
                    ["ANNUAL AVERAGES"], [NAN, 2004, 1.0, 2.0, 3.0]],
    })


@pytest.fixture
def yearbook_dir(tmp_path):
    builders = {2005: _book_2005, 2014: _book_2014}
    for book in YEARBOOKS:
        path = tmp_path / book.filename
        if book.vintage in builders:
            builders[book.vintage](path)
        else:
            _book_2023f(path, book.vintage)
    return tmp_path


def _cell(flows, region, typ, process, supply_use, year):
    hit = flows[(flows["Region"] == region) & (flows["Type"] == typ)
                & (flows["Process"] == process) & (flows["Supply_Use"] == supply_use)
                & (flows["Year"] == year)]
    assert len(hit) == 1, f"{region}/{typ}/{process}/{supply_use}/{year}: {len(hit)} rows"
    return hit.iloc[0]


def test_the_newest_vintage_gives_each_flow_cell(yearbook_dir):
    flows = parse_yearbooks(yearbook_dir).flows
    cell = _cell(flows, "Chile", "Concentrates", "Mining", "Supply", 2004)
    assert cell["Value"] == 2025.0 and cell["Year_loaded_from_file"] == 2025
    # every layout reads its labels the same way: a footnote marker goes, U.S. is named out
    assert {"Chile", "United States"} <= set(flows["Region"])
    assert not flows["Region"].str.contains(r"\d/").any()


def test_benelux_keeps_its_name(yearbook_dir):
    """The footnote 'Benelux 3/' once lost its last letter in all three parsers."""
    flows = parse_yearbooks(yearbook_dir).flows
    benelux = flows[flows["Region"].str.startswith("Benelu")]
    assert set(benelux["Region"]) == {"Benelux"}
    assert set(benelux["Process"]) == {"Semi"}


def test_every_layout_yields_stock_levels_and_the_net_addition_of_the_year(yearbook_dir):
    parse = parse_yearbooks(yearbook_dir)
    chile = parse.nas[(parse.nas["Region"] == "Chile") & (parse.nas["Year"] == 2005)]
    legs = {(r["Process"]): r["Value"] for _, r in chile.iterrows()}
    assert legs == {"Cathode_Pool": pytest.approx(2.0), "USC": pytest.approx(1.0)}
    # every layout read its stock sheets: a level per vintage, the newest vintage's net addition
    assert set(parse.stocks["Year_loaded_from_file"]) == {2005, 2014, 2023, 2025}
    assert set(parse.stocks["Stock_type"]) == {"PMC", "Exchanges"}
    # the net additions are rows of the flow table
    assert _cell(parse.flows, "Chile", "PSC", "Cathode_Pool", "Supply", 2005)["Value"] == 2.0


def test_the_parse_records_the_yearbooks_it_read(yearbook_dir):
    parse = parse_yearbooks(yearbook_dir)
    assert sorted(parse.yearbooks) == [2005, 2014, 2023, 2025]
    for book in YEARBOOKS:
        rec = parse.yearbooks[book.vintage]
        assert rec["file"] == book.filename
        assert rec["sha256"] == hashlib.sha256((yearbook_dir / book.filename).read_bytes()
                                               ).hexdigest()


def test_a_missing_yearbook_raises_and_names_it(yearbook_dir):
    (yearbook_dir / "ICSG 2014 Statistical Yearbook.xlsx").unlink()
    with pytest.raises(FileNotFoundError, match="2014"):
        parse_yearbooks(yearbook_dir)


def test_each_layout_names_its_header_row_offsets():
    """The offsets are module constants a new layout copies and changes."""
    assert (icsg_2005.HEADER_ROW, icsg_2005.HEADER_ROW_SXEW) == (0, 1)
    assert (icsg_2014.HEADER_ROW, icsg_2014.HEADER_ROW_SXEW) == (2, 3)
    assert icsg_2023f.HEADER_ROW == 2
