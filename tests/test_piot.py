"""
test_piot.py
============
Stage 6 · Slices 5–6 — the PIOT as a construct family: the market-share process
network (issue #25, ADR 0037), then A/L with footprints,
embodied trade (#21) and the ew-MFA indicators, multipliers and SDA (#22).
The toy chain is test_psut's.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_psut import (  # noqa: E402
    CC_TOTALS_2020, PERIODS, PROCS, ROLE_OF_SUB, VALUATIONS, _full_vector,
    _year_results,
    _make_toy_acc,
)


@pytest.fixture
def psut():
    from pysuto.psut import PSUT
    acc = _make_toy_acc()
    return PSUT.from_results(_year_results(acc, _full_vector(acc)), acc)


@pytest.fixture
def world(psut):
    return psut.aggregate(region="World", keep_crossings=True)


def _hand_psut(rows, nodes):
    """A PSUT straight from rows — no accounting structure needed."""
    from pysuto.psut import PSUT
    from pysuto.tidyview import Provenance
    table = pd.DataFrame(rows, columns=["period", "valuation", "block", "edge_id",
                                        "from_region", "from_sector", "from_entity",
                                        "to_region", "to_sector", "to_entity", "val"])
    nodes = pd.DataFrame(nodes, columns=["sector", "entity", "region", "entity_sub"])
    nodes["role"] = nodes["entity_sub"].map(ROLE_OF_SUB)
    return PSUT(table, nodes, valuations=["CC"], primary="CC",
                provenance=Provenance(acc_id="hand"))


# ---------------------------------------------------------------------------
# 1) Single producer → identity edges; the blocks and the traded split carry over
# ---------------------------------------------------------------------------

def test_single_producer_gives_identity_edges(world):
    piot = world.to_piot("market_share")
    D = piot.D("2020")
    assert D.shape == (2, 2)
    assert D.loc[("World", "Mining"), ("World", "Ore")] == 1.0
    assert D.loc[("World", "Smelting"), ("World", "Cathode")] == 1.0
    assert D.to_numpy().sum() == 2.0
    Z = piot.Z("2020")
    assert Z.index.equals(Z.columns) and Z.index.names == ["region", "process"]
    assert Z.loc[("World", "Mining"), ("World", "Smelting")] == 160.0
    assert Z.to_numpy().sum() == 160.0

    t = piot.table.query("period == '2020' and valuation == 'CC'")
    assert set(t["block"]) == {"Z", "Y", "E", "O", "P"}
    assert t.groupby("block")["val"].sum().to_dict() == pytest.approx(
        {"Z": 160.0, "Y": 151.0, "E": 160.0, "O": 5.0, "P": 14.0})
    z = t[t["block"] == "Z"].set_index("region_crossed")["val"].to_dict()
    assert z == {False: 140.0, True: 20.0}                          # the traded split survives
    assert t.loc[(t["block"] == "Y") & t["region_crossed"], "val"].sum() == 6.0
    assert set(t.loc[t["block"] == "Z", "commodity"]) == {"Ore"}
    assert set(t.loc[t["block"] == "Y", "commodity"]) == {"Cathode"}
    assert set(t.loc[t["block"] == "E", "commodity"]) == {"Nature"}
    assert set(t.loc[t["block"] == "P", "commodity"]) == {"Slag"}
    assert (t.loc[t["block"] == "Z", "to_entity"] == "Process").all()
    assert (t.loc[t["block"] == "Y", "to_entity"] == "SB").all()
    assert (piot.construct, piot.primary) == ("market_share", "CC")
    assert piot.aggregation == world.aggregation and piot.acc_id == "toy"
    assert piot.provenance is world.provenance          # one value, shared by reference
    assert piot.acc_ref == world.acc_ref
    assert "PIOT(construct='market_share'" in repr(piot)


# ---------------------------------------------------------------------------
# 2) Two producers: the market share splits use and final use between them
# ---------------------------------------------------------------------------

def test_market_share_splits_use_and_final_use_between_producers():
    nodes = [("P1", "Process", "A", None), ("P2", "Process", "A", None),
             ("F", "Flow", "A", None), ("Q", "Process", "A", None), ("FD", "SB", "A", "FD")]
    rows = [("2020", "CC", "S", 0, "A", "P1", "Process", "A", "F", "Flow", 60.0),
            ("2020", "CC", "S", 1, "A", "P2", "Process", "A", "F", "Flow", 40.0),
            ("2020", "CC", "U", 2, "A", "F", "Flow", "A", "Q", "Process", 80.0),
            ("2020", "CC", "Y", 3, "A", "F", "Flow", "A", "FD", "SB", 20.0)]
    piot = _hand_psut(rows, nodes).to_piot()
    D = piot.D()
    assert D.loc[("A", "P1"), ("A", "F")] == pytest.approx(0.6)
    assert D.loc[("A", "P2"), ("A", "F")] == pytest.approx(0.4)
    edges = piot.table.set_index(["block", "from_sector", "to_sector"])["val"]
    assert edges[("Z", "P1", "Q")] == pytest.approx(48.0)
    assert edges[("Z", "P2", "Q")] == pytest.approx(32.0)
    assert edges[("Y", "P1", "FD")] == pytest.approx(12.0)
    assert edges[("Y", "P2", "FD")] == pytest.approx(8.0)
    # every producer's supply is fully attributed: Σ_q edge(p→q, f) + Σ_d edge(p→d, f) = S[p, f]
    per_producer = piot.table.groupby("from_sector")["val"].sum()
    assert per_producer["P1"] == pytest.approx(60.0) and per_producer["P2"] == pytest.approx(40.0)
    Z = piot.Z()
    assert Z.loc[("A", "P1"), ("A", "Q")] == pytest.approx(48.0) and Z.to_numpy().sum() == pytest.approx(80.0)
    assert "region_crossed" not in piot.table.columns          # none stamped upstream


def test_use_of_an_unsupplied_commodity_raises():
    nodes = [("F", "Flow", "A", None), ("Q", "Process", "A", None)]
    rows = [("2020", "CC", "U", 0, "A", "F", "Flow", "A", "Q", "Process", 80.0)]
    with pytest.raises(ValueError, match="nobody supplies"):
        _hand_psut(rows, nodes).to_piot()


# ---------------------------------------------------------------------------
# 3) Conservation on the three-region toy, every period and valuation
# ---------------------------------------------------------------------------

def test_allocation_conserves_every_producers_supply(psut):
    piot = psut.to_piot()
    key = ["period", "valuation", "from_region", "from_sector"]
    supply = psut.table[psut.table["block"] == "S"].groupby(key + ["to_region", "to_sector"])["val"].sum()
    attributed = (piot.table[piot.table["block"].isin(["Z", "Y"])]
                      .groupby(key + ["commodity_region", "commodity"])["val"].sum())
    attributed.index = attributed.index.set_names(supply.index.names)
    pd.testing.assert_series_equal(attributed.sort_index(), supply.sort_index())
    for block_in, block_out in (("U", "Z"), ("Y", "Y")):
        a = psut.table[psut.table["block"] == block_in].groupby(["period", "valuation"])["val"].sum()
        b = piot.table[piot.table["block"] == block_out].groupby(["period", "valuation"])["val"].sum()
        pd.testing.assert_series_equal(a, b)
    for block in ("E", "O", "P"):
        a = psut.table[psut.table["block"] == block].groupby(["period", "valuation"])["val"].sum()
        b = piot.table[piot.table["block"] == block].groupby(["period", "valuation"])["val"].sum()
        pd.testing.assert_series_equal(a, b)
    Z = piot.Z("2020")
    assert Z.index.equals(PROCS)                                # region C present, all zero
    assert (Z.loc["C"] == 0).all().all() and (Z["C"] == 0).all().all()
    assert Z.loc[("B", "Mining"), ("A", "Smelting")] == 20.0    # the cross-region use, re-attributed
    assert piot.Z("2020", "Mass").to_numpy().sum() == pytest.approx(3 * 160.0)


# ---------------------------------------------------------------------------
# 4) The family's other members are stubs, loudly
# ---------------------------------------------------------------------------

def test_other_construct_is_a_stub(psut):
    with pytest.raises(NotImplementedError, match="#20"):
        psut.to_piot("suh_product")
    with pytest.raises(ValueError, match="construct"):
        psut.to_piot("bogus")


def test_calculus_works_on_a_plain_piot(psut):
    piot = psut.to_piot()
    assert piot.A("2020").shape == (6, 6)
    assert piot.L("2020").shape == (6, 6)


def test_level_argument_is_gone(psut):
    with pytest.raises(TypeError):
        psut.to_piot(level="L")


def test_periods_and_resolve(psut):
    piot = psut.to_piot()
    assert piot.periods() == PERIODS and piot.latest() == "2021"
    assert piot.resolve() == ("2021", "CC") and piot.resolve(2020, "Mass") == ("2020", "Mass")
    with pytest.raises(KeyError, match="PIOT"):
        piot.Z("1999")
    assert piot.valuations == VALUATIONS


# ---------------------------------------------------------------------------
# 5) The process-network Sankey through the shared renderer
# ---------------------------------------------------------------------------

def test_process_network_sankey(world):
    pytest.importorskip("plotly")
    from pysuto.diag.psut import SankeySpec, sankey_tables
    piot = world.to_piot()
    nodes, links = sankey_tables(piot, SankeySpec(period="2020"))
    assert set(nodes["label"]) == {"Nature", "Scrap", "Mining", "Smelting", "Use", "Slag"}   # no commodity nodes
    assert "commodity" in links.columns
    z = links[links["block"] == "Z"]
    assert set(z["cls"]) == {"use", "traded"} and set(z["commodity"]) == {"Ore"}
    assert z["value"].sum() == pytest.approx(160.0)
    assert any("Z · use · Ore" == h for h in links["hover"]) and any("Z · traded · Ore" == h for h in links["hover"])
    fig = piot.sankey("2020")
    d = fig.to_dict()
    assert "process-network Sankey" in d["layout"]["title"]["text"]
    assert sum(d["data"][0]["link"]["value"]) == pytest.approx(160.0 + 151.0 + 160.0 + 5.0 + 14.0)
    # the two Sankeys agree on every boundary total
    _, psut_links = sankey_tables(world, SankeySpec(period="2020"))
    for block in ("E", "O", "P", "Y"):
        assert (links.loc[links["block"] == block, "value"].sum()
                == pytest.approx(psut_links.loc[psut_links["block"] == block, "value"].sum()))
    assert CC_TOTALS_2020["S"] == 311.0                          # the toy's supply, for the record


# ---------------------------------------------------------------------------
# 6) Levels A and L: x = Z·1 + y, A = Z·x̂⁻¹, L·y = x
# ---------------------------------------------------------------------------

def test_leontief_identities_on_the_world_toy(world):
    piot = world.to_piot()
    x, y = piot.x("2020"), piot.y("2020")
    assert x.to_dict() == {("World", "Mining"): 160.0, ("World", "Smelting"): 151.0}
    assert y.to_dict() == {("World", "Mining"): 0.0, ("World", "Smelting"): 151.0}
    A = piot.A("2020")
    assert A.loc[("World", "Mining"), ("World", "Smelting")] == pytest.approx(160.0 / 151.0)
    assert A.to_numpy().sum() == pytest.approx(160.0 / 151.0)     # the only non-zero coefficient
    L = piot.L("2020")
    np.testing.assert_allclose((np.eye(2) - A.to_numpy()) @ L.to_numpy(), np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(L.to_numpy() @ y.to_numpy(), x.to_numpy(), rtol=1e-10, atol=1e-9)
    assert piot.y("2020", by="fd").shape == (2, 1) and piot.y("2020", by="fd").columns.names == ["region", "final_demand"]
    assert piot.L("2020") is piot.L("2020")                       # cached


def test_leontief_identities_on_the_three_region_toy(psut):
    piot = psut.to_piot()
    for period in PERIODS:
        for valuation in VALUATIONS:
            A, L = piot.A(period, valuation), piot.L(period, valuation)
            x, y = piot.x(period, valuation), piot.y(period, valuation)
            np.testing.assert_allclose(L.to_numpy() @ y.to_numpy(), x.to_numpy(), rtol=1e-10, atol=1e-9)
            np.testing.assert_allclose(A.to_numpy() @ x.to_numpy() + y.to_numpy(), x.to_numpy(), rtol=1e-10, atol=1e-9)
            assert (A.loc[:, "C"] == 0).all().all()               # no output → zero column
            assert L.loc[("C", "Mining"), ("C", "Mining")] == 1.0
    A = piot.A("2020")
    assert A.loc[("B", "Mining"), ("A", "Smelting")] == pytest.approx(20.0 / 115.0)   # ore from B per unit of Smelting/A


# ---------------------------------------------------------------------------
# 7) Footprints and embodied trade (#21)
# ---------------------------------------------------------------------------

def test_footprint_sums_to_total_extraction(psut):
    piot = psut.to_piot()
    e = piot.intensity("E", "2020")
    assert e[("A", "Mining")] == 1.0 and e[("B", "Mining")] == 1.0 and e[("A", "Smelting")] == 0.0
    fp = piot.footprint("E", "2020")
    assert fp.index.names == ["region", "final_demand"]
    assert fp[("A", "Use")] == pytest.approx(100.0 + 20.0 + 6.0 * 40.0 / 36.0)
    assert fp[("B", "Use")] == pytest.approx(30.0 * 40.0 / 36.0)
    assert fp.sum() == pytest.approx(160.0)                       # Σ e·L·y = Σ e·x = total E
    assert piot.footprint("E", "2020", by=None) == pytest.approx(160.0)
    assert piot.footprint("E", "2020", by="region").to_dict() == pytest.approx(
        {"A": 126.0 + 2.0 / 3.0, "B": 33.0 + 1.0 / 3.0})
    assert piot.footprint("O", "2020", by=None) == pytest.approx(5.0)   # the scrap input, too
    with pytest.raises(ValueError, match="extension"):
        piot.intensity("S")


def test_embodied_trade_rows_are_extraction_and_columns_are_rmc(psut):
    piot = psut.to_piot()
    M = piot.embodied_trade("E", "2020")
    assert list(M.index) == ["A", "B", "C"] and list(M.columns) == ["A", "B"]
    assert M.loc["A", "A"] == pytest.approx(100.0)
    assert M.loc["B", "A"] == pytest.approx(20.0 + 6.0 * 40.0 / 36.0)
    assert M.loc["B", "B"] == pytest.approx(30.0 * 40.0 / 36.0)
    assert M.loc["C"].sum() == 0.0
    pd.testing.assert_series_equal(M.sum(axis=1).rename(None), pd.Series({"A": 100.0, "B": 60.0, "C": 0.0}), check_names=False)
    pd.testing.assert_series_equal(M.sum(axis=0), piot.footprint("E", "2020", by="region"), check_names=False)


# ---------------------------------------------------------------------------
# 8) ew-MFA indicators, multipliers, SDA (#22)
# ---------------------------------------------------------------------------

def test_ew_mfa_identities(psut):
    piot = psut.to_piot()
    m = piot.ew_mfa("2020")
    assert list(m.index) == ["A", "B", "C"]
    assert m.loc["A", "DE"] == 100.0 and m.loc["B", "DE"] == 60.0 and m.loc["C", "DE"] == 0.0
    assert m.loc["A", "imports"] == pytest.approx(26.0) and m.loc["A", "exports"] == 0.0   # ore 20 + cathode 6
    assert m.loc["B", "exports"] == pytest.approx(26.0) and m.loc["B", "imports"] == 0.0
    pd.testing.assert_series_equal(m["DMI"], m["DE"] + m["imports"], check_names=False)
    pd.testing.assert_series_equal(m["DMC"], m["DMI"] - m["exports"], check_names=False)
    pd.testing.assert_series_equal(m["PTB"], m["imports"] - m["exports"], check_names=False)
    assert m.loc["B", "DMC"] == pytest.approx(34.0) and m.loc["B", "RMC"] == pytest.approx(33.0 + 1.0 / 3.0)
    assert m["RMC"].sum() == pytest.approx(m["DE"].sum())          # closed world
    # World collapse with crossings: traded rows count as both import and export
    w = psut.aggregate(region="World", keep_crossings=True).to_piot().ew_mfa("2020")
    assert w.loc["World", "imports"] == w.loc["World", "exports"] == pytest.approx(26.0)
    assert w.loc["World", "DMC"] == w.loc["World", "DE"] == w.loc["World", "RMC"] == pytest.approx(160.0)


def test_multipliers_and_sda(psut):
    piot = psut.to_piot()
    mult = piot.multipliers("2020")
    assert mult[("A", "Smelting")] == pytest.approx(1.0 + 100.0 / 115.0 + 20.0 / 115.0)
    assert mult[("A", "Mining")] == 1.0 and mult[("C", "Mining")] == 1.0
    d = piot.sda("2020", "2021")                                  # 2021 = 1.1 × 2020: same technology
    np.testing.assert_allclose(d["technology"].to_numpy(), 0.0, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(d["final_demand"].to_numpy(), d["dx"].to_numpy(), rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(d["dx"].to_numpy(), 0.1 * piot.x("2020").to_numpy(), rtol=1e-10, atol=1e-9)
    assert d.loc[("A", "Smelting"), "x_b"] == pytest.approx(115.0 * 1.1)


# ---------------------------------------------------------------------------
# 9) Review fixes (#286): the singular network, bad arguments, an SDA with technology
# ---------------------------------------------------------------------------

_TWO_PROCESS_NODES = [("P", "Process", "A", None), ("Q", "Process", "A", None),
                      ("f", "Flow", "A", None), ("g", "Flow", "A", None),
                      ("FD", "SB", "A", "FD")]


def _cycle_rows(period, p_to_q, fd):
    """P → f → Q → g → P (a closed cycle when ``fd == 0``), plus ``fd`` of g to final use."""
    rows = [(period, "CC", "S", 0, "A", "P", "Process", "A", "f", "Flow", p_to_q),
            (period, "CC", "S", 1, "A", "Q", "Process", "A", "g", "Flow", p_to_q + fd),
            (period, "CC", "U", 2, "A", "f", "Flow", "A", "Q", "Process", p_to_q),
            (period, "CC", "U", 3, "A", "g", "Flow", "A", "P", "Process", p_to_q)]
    if fd:
        rows.append((period, "CC", "Y", 4, "A", "g", "Flow", "A", "FD", "SB", fd))
    return rows


def test_a_closed_cycle_without_leakage_has_no_total_requirements():
    piot = _hand_psut(_cycle_rows("2020", 10.0, 0.0), _TWO_PROCESS_NODES).to_piot()
    assert piot.A("2020").to_numpy().tolist() == [[0.0, 1.0], [1.0, 0.0]]
    with pytest.raises(ValueError, match=r"ρ\(A\) = 1 ≥ 1 in 2020/CC"):
        piot.L("2020")


def test_a_network_that_amplifies_has_no_total_requirements():
    # P and Q each take more of the other's output than they make: rho(A) = 2 > 1
    piot = _hand_psut(_cycle_rows("2020", 10.0, 0.0), _TWO_PROCESS_NODES).to_piot()
    piot._cache[("A", "2020", "CC")] = pd.DataFrame(
        [[0.0, 2.0], [2.0, 0.0]], index=piot.A("2020").index,
        columns=piot.A("2020").columns)
    with pytest.raises(ValueError, match=r"ρ\(A\) = 2 ≥ 1 in 2020/CC"):
        piot.L("2020")


def test_the_empty_slices_are_zero_frames_and_bad_arguments_raise():
    nodes = [("N", "SB", "A", "Nature"), ("P", "Process", "A", None),
             ("FD", "SB", "A", "FD")]
    rows = [("2020", "CC", "E", 0, "A", "N", "SB", "A", "P", "Process", 5.0)]
    piot = _hand_psut(rows, nodes).to_piot()           # extraction only
    assert piot.Z("2020").to_numpy().tolist() == [[0.0]]
    assert piot.D("2020").shape == (1, 0)
    assert piot.y("2020", by="fd").to_numpy().tolist() == [[0.0]]
    assert piot.y("2020").to_numpy().tolist() == [0.0]
    with pytest.raises(ValueError, match="by must be None or 'fd'"):
        piot.y("2020", by="region")
    with pytest.raises(ValueError, match="by must be 'fd', 'region' or None"):
        piot.footprint("E", "2020", by="bogus")
    with pytest.raises(ValueError, match="extension must be 'E' or 'O'"):
        piot.intensity("P", "2020")


def test_sda_with_a_changed_technology_sums_to_the_change_in_Ly():
    """Technology moves between the periods (``A[P,Q]`` 1 → 2), so both terms are non-zero
    and they add up to ``L_b y_b − L_a y_a``, which is ``x_b − x_a`` where ``L y = x``."""
    rows = _cycle_rows("2020", 10.0, 10.0)
    rows += [("2021", "CC", "S", 0, "A", "P", "Process", "A", "f", "Flow", 20.0),
             ("2021", "CC", "S", 1, "A", "Q", "Process", "A", "g", "Flow", 10.0),
             ("2021", "CC", "U", 2, "A", "f", "Flow", "A", "Q", "Process", 20.0),
             ("2021", "CC", "Y", 3, "A", "g", "Flow", "A", "FD", "SB", 10.0)]
    piot = _hand_psut(rows, _TWO_PROCESS_NODES).to_piot()
    d = piot.sda("2020", "2021")
    assert np.abs(d["technology"].to_numpy()).max() > 1.0
    np.testing.assert_allclose(d["technology"] + d["final_demand"], d["dx"],
                               rtol=1e-10, atol=1e-12)
    L, y = piot.L("2021").to_numpy(), piot.y("2021").to_numpy()
    np.testing.assert_allclose(d["x_b"].to_numpy(), L @ y, rtol=1e-10)


def test_values_are_in_the_unit_of_their_valuation(psut):
    piot = psut.to_piot()
    assert (piot.unit_of("CC"), piot.unit_of("Mass")) == ("kt CC", "kt")
