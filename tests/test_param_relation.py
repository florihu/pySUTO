"""
test_param_relation.py
======================
Unit tests for pysuto.relation.param_relation — CSV-driven A→B parametric edge
relation resolver, shared by Stage-2 ParametricImputer and Stage-3
RatioConstraintBuilder / RatioBoundBuilder.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import pysuto.relation.param_relation as pr
from pysuto.relation.param_relation import (
    ParamRelationResolver,
    ResolvedRelation,
    expand_edge_index,
)
from pysuto.relation.params import SELECTOR_KEYS, ParamRow


# =============================================================================
# Minimal mock accounting structure (mirrors tests/test_imputation.py::MockAcc)
# =============================================================================

class MockAcc:
    """
    Small accounting structure for resolver tests.

    Nodes:
        0  Mining / Process / A
        1  Ore    / Flow    / A
        2  Mining / Process / B
        3  Ore    / Flow    / B

    Edges:
        0  0→1  t=2020  Mass    Mining/A → Ore/A
        1  2→3  t=2020  Mass    Mining/B → Ore/B
        2  0→1  t=2020  CC      same pair, CC valuation
        3  2→3  t=2020  CC      same pair, CC valuation
        4  1→0  t=2020  Mass    Ore/A → Mining/A
        5  3→2  t=2020  Mass    Ore/B → Mining/B
        6  0→1  t=2021  Mass    Mining/A → Ore/A, next year
        7  2→3  t=2021  Mass    Mining/B → Ore/B, next year
    """

    def __init__(self) -> None:
        self.node_index = pd.DataFrame(
            {
                "sector": ["Mining", "Ore", "Mining", "Ore"],
                "entity": ["Process", "Flow", "Process", "Flow"],
                "region": ["A", "A", "B", "B"],
            },
            index=[0, 1, 2, 3],
        )
        self.edge_index = pd.DataFrame(
            {
                "edge_id":   [0, 1, 2, 3, 4, 5, 6, 7],
                "from_id":   [0, 2, 0, 2, 1, 3, 0, 2],
                "to_id":     [1, 3, 1, 3, 0, 2, 1, 3],
                "time":      ["2020", "2020", "2020", "2020", "2020", "2020", "2021", "2021"],
                "valuation": ["Mass", "Mass", "CC",   "CC",   "Mass", "Mass", "Mass", "Mass"],
            }
        )
        self.n_edges = 8


@pytest.fixture
def acc():
    return MockAcc()


def _row(**kwargs) -> ParamRow:
    """Build a ParamRow with wildcards on every unspecified selector; keywords that are
    not selectors set the row's other fields."""
    selectors = dict.fromkeys(SELECTOR_KEYS, "*")
    selectors.update({k: v for k, v in kwargs.items() if k in SELECTOR_KEYS})
    rest = {k: v for k, v in kwargs.items() if k not in SELECTOR_KEYS}
    return ParamRow(selectors=selectors, **rest)


# =============================================================================
# specificity — count non-wildcard A-fields
# =============================================================================

class TestSpecificity:

    def test_all_wildcards_is_zero(self):
        assert _row().specificity == 0

    def test_one_concrete_field_is_one(self):
        assert _row(a_sector_from="Mining").specificity == 1

    def test_b_fields_do_not_count(self):
        assert _row(b_sector_from="Mining").specificity == 0

    def test_all_concrete_is_eight(self):
        row = _row(
            a_sector_from="Mining", a_entity_from="Process", a_region_from="A",
            a_sector_to="Ore",     a_entity_to="Flow",      a_region_to="A",
            a_time="2020",         a_valuation="Mass",
        )
        assert row.specificity == 8


# =============================================================================
# expand_edge_index — decode sector/entity/region
# =============================================================================

class TestExpandEdgeIndex:

    def test_adds_decoded_columns(self, acc):
        ei = expand_edge_index(acc.edge_index, acc.node_index)
        for col in ("sector_from", "entity_from", "region_from",
                    "sector_to",   "entity_to",   "region_to"):
            assert col in ei.columns
        # Edge 0: 0→1 = Mining/Process/A → Ore/Flow/A
        row0 = ei[ei["edge_id"] == 0].iloc[0]
        assert (row0["sector_from"], row0["entity_from"], row0["region_from"]) == ("Mining", "Process", "A")
        assert (row0["sector_to"],   row0["entity_to"],   row0["region_to"])   == ("Ore",    "Flow",    "A")


# =============================================================================
# ParamRelationResolver — the resolver itself
# =============================================================================

class TestResolverExplicitA:

    def test_single_explicit_a_match(self, acc):
        """Fully-pinned A-selector resolves to exactly one A edge."""
        resolver = ParamRelationResolver(acc)
        # A: Mining/Process/A → Ore/Flow/A at t=2020, Mass → edge 0 only
        row = _row(
            a_sector_from="Mining", a_entity_from="Process", a_region_from="A",
            a_sector_to="Ore",      a_entity_to="Flow",      a_region_to="A",
            a_time="2020",          a_valuation="Mass",
            # B fully wildcard ⇒ every edge in the index qualifies
        )
        results = list(resolver.resolve_row(row))
        a_ids = {r.a_edge_id for r in results}
        assert a_ids == {0}
        # Specificity = 8 non-wildcard A-fields
        assert all(r.specificity == 8 for r in results)


class TestResolverWildcards:

    def test_wildcard_a_region_matches_both_regions(self, acc):
        """Wildcard on a_region_from expands across both regions."""
        resolver = ParamRelationResolver(acc)
        row = _row(
            a_sector_from="Mining", a_entity_from="Process",
            a_sector_to="Ore",      a_entity_to="Flow",
            a_time="2020",          a_valuation="Mass",
            # a_region_from / a_region_to wildcard
            b_sector_from="Mining", b_entity_from="Process",  # restrict B too
            b_sector_to="Ore",      b_entity_to="Flow",
            b_time="2020",          b_valuation="Mass",
            b_region_from="same",   b_region_to="same",
        )
        results = list(resolver.resolve_row(row))
        a_ids = {r.a_edge_id for r in results}
        # Should hit both region-A and region-B at t=2020, Mass: edges 0 and 1
        assert a_ids == {0, 1}


class TestResolverOneWildcardSet:

    @pytest.mark.parametrize("cell", ["*", "nan", "NaN", "none", "NONE", "None", "",
                                      None, float("nan")])
    def test_every_wildcard_spelling_matches_everything(self, acc, cell):
        resolver = ParamRelationResolver(acc)
        row = _row(a_region_from=cell, a_time=cell, a_valuation=cell)
        assert resolver.match_a_edges(row) == resolver.match_a_edges(_row())
        assert len(resolver.match_a_edges(row)) == 8

    def test_same_is_a_params_extension_and_a_wildcard_is_not_same(self, acc):
        resolver = ParamRelationResolver(acc)
        row = _row(a_region_to="same", a_time="2020", a_valuation="Mass")
        assert set(resolver.match_a_edges(row)) == {0, 1, 4, 5}
        # masks' selector matcher knows no ``same``: it is a plain label there
        from pysuto.masks import match_selector
        assert not match_selector(np.array(["A", "B"]), "same").any()


class TestResolverSameDirective:

    def test_a_region_to_same_couples_regions(self, acc):
        """'same' on a_region_to constrains region_to=region_from."""
        resolver = ParamRelationResolver(acc)
        row = _row(
            a_sector_from="Mining", a_entity_from="Process",
            a_sector_to="Ore",      a_entity_to="Flow",
            a_region_to="same",   # tie region_to to region_from
            a_time="2020",          a_valuation="Mass",
        )
        results = list(resolver.resolve_row(row))
        # Both A-region values get matched but only if region_to == region_from.
        # Edges 0 (A→A) and 1 (B→B) qualify; cross-region edges do not exist
        # in the fixture so this just confirms both intra-region edges resolve.
        a_ids = {r.a_edge_id for r in results}
        assert a_ids == {0, 1}


class TestResolverBSideSame:

    def test_b_sector_from_same_constrains_b_to_a(self, acc):
        """B with all 'same' should resolve B to the same edge as A."""
        resolver = ParamRelationResolver(acc)
        row = _row(
            a_sector_from="Mining", a_entity_from="Process", a_region_from="A",
            a_sector_to="Ore",      a_entity_to="Flow",      a_region_to="A",
            a_time="2020",          a_valuation="Mass",
            b_sector_from="same",   b_entity_from="same",    b_region_from="same",
            b_sector_to="same",     b_entity_to="same",      b_region_to="same",
            b_time="same",          b_valuation="same",
        )
        results = list(resolver.resolve_row(row))
        assert len(results) == 1
        assert results[0].a_edge_id == results[0].b_edge_id == 0


class TestResolverNoMatch:

    def test_selector_with_no_matching_edge_yields_nothing(self, acc):
        resolver = ParamRelationResolver(acc)
        row = _row(
            a_sector_from="Nonexistent",  # no such sector in the fixture
            a_entity_from="Process",      a_region_from="A",
            a_sector_to="Ore",            a_entity_to="Flow",      a_region_to="A",
            a_time="2020",                a_valuation="Mass",
        )
        results = list(resolver.resolve_row(row))
        assert results == []


class TestResolverRowPassthrough:

    def test_resolved_relation_carries_originating_row(self, acc):
        resolver = ParamRelationResolver(acc)
        row = _row(
            a_sector_from="Mining", a_entity_from="Process", a_region_from="A",
            a_sector_to="Ore",      a_entity_to="Flow",      a_region_to="A",
            a_time="2020",          a_valuation="Mass",
            value_nominal=2.5, unc_type="sd", value_sd=0.1,
        )
        results = list(resolver.resolve_row(row))
        assert len(results) >= 1
        for r in results:
            assert isinstance(r, ResolvedRelation)
            # Resolver yields the same ParamRow object → adapters can read extra fields
            assert r.row is row
            assert r.row.value_nominal == 2.5
            assert r.row.unc_type == "sd"


class TestResolverBValuation:

    def test_b_valuation_picks_specific_edge(self, acc):
        """B-side concrete valuation routes A=Mass edge to B=CC counterpart."""
        resolver = ParamRelationResolver(acc)
        row = _row(
            a_sector_from="Mining", a_entity_from="Process", a_region_from="A",
            a_sector_to="Ore",      a_entity_to="Flow",      a_region_to="A",
            a_time="2020",          a_valuation="Mass",
            # B targets the CC valuation copy of the same physical pair
            b_sector_from="same",   b_entity_from="same",    b_region_from="same",
            b_sector_to="same",     b_entity_to="same",      b_region_to="same",
            b_time="same",          b_valuation="CC",
        )
        results = list(resolver.resolve_row(row))
        assert len(results) == 1
        assert results[0].a_edge_id == 0   # Mining→Ore/A 2020 Mass
        assert results[0].b_edge_id == 2   # Mining→Ore/A 2020 CC


# ---------------------------------------------------------------------------
# conc nominal lookup — (sector, region) with a region wildcard (ADR 0029)
# ---------------------------------------------------------------------------

def _conc_csv(tmp_path, rows, name="conc.csv"):
    cols = ["param_id", "param_type", "a_sector_from", "a_region_from",
            "a_valuation", "value_nominal"]
    p = tmp_path / name
    pd.DataFrame(rows, columns=cols).to_csv(p, index=False)
    return p


class TestConcNominalLookup:
    def test_wildcard_row_keys_on_star(self, tmp_path):
        p = _conc_csv(tmp_path, [
            ["concconcentratesupply", "concentration", "Concentrate", "*", "Mass", 0.275],
        ])
        assert pr.conc_nominal_lookup(p, gross="Mass") == {("Concentrate", "*"): 0.275}

    def test_the_gross_label_is_the_callers(self, tmp_path):
        """A case whose gross valuation is not called Mass reads its own rows (#119)."""
        p = _conc_csv(tmp_path, [
            ["a", "concentration", "Concentrate", "*", "Gross", 0.275],
            ["b", "concentration", "Matte",       "*", "Mass",  0.6],
        ])
        assert pr.conc_nominal_lookup(p, gross="Gross") == {("Concentrate", "*"): 0.275}

    def test_use_rows_and_cc_rows_are_ignored(self, tmp_path):
        p = _conc_csv(tmp_path, [
            ["concconcentratesupply", "concentration", "Concentrate", "*", "Mass", 0.275],
            ["concconcentrateuse", "concentration", "*", "*", "Mass", 0.275],
            ["notaconc", "efficiency", "Concentrate", "*", "Mass", 0.8],
        ])
        assert pr.conc_nominal_lookup(p, gross="Mass") == {("Concentrate", "*"): 0.275}

    def test_later_file_layers_over_earlier(self, tmp_path):
        a = _conc_csv(tmp_path, [
            ["concconcentratesupply", "concentration", "Concentrate", "*", "Mass", 0.275],
        ], "a.csv")
        b = _conc_csv(tmp_path, [
            ["cgsupplychile2015", "concentration", "Concentrate", "Chile", "Mass", 0.32],
        ], "b.csv")
        out = pr.conc_nominal_lookup(a, b, gross="Mass")
        assert out == {("Concentrate", "*"): 0.275, ("Concentrate", "Chile"): 0.32}
        assert pr.conc_sectors(out) == {"Concentrate"}

    def test_region_rows_do_not_collapse_onto_one_survivor(self, tmp_path):
        """The bug this keying exists to prevent: a sector-keyed dict would
        keep whichever region row happened to come last."""
        p = _conc_csv(tmp_path, [
            ["a", "concentration", "Concentrate", "Chile", "Mass", 0.32],
            ["b", "concentration", "Concentrate", "Peru", "Mass", 0.24],
            ["c", "concentration", "Concentrate", "*", "Mass", 0.275],
        ])
        out = pr.conc_nominal_lookup(p, gross="Mass")
        assert len(out) == 3
        assert out[("Concentrate", "Chile")] == 0.32
        assert out[("Concentrate", "Peru")] == 0.24


class TestConcFor:
    LOOKUP = {("Concentrate", "*"): 0.275, ("Concentrate", "Chile"): 0.32,
              ("Cathode", "*"): 0.9975}

    def test_exact_match_beats_wildcard(self):
        got = pr.conc_for(self.LOOKUP, ["Concentrate", "Concentrate"],
                          ["Chile", "Peru"])
        assert list(got) == [0.32, 0.275]

    def test_unknown_sector_is_nan_not_zero(self):
        got = pr.conc_for(self.LOOKUP, ["Scrap"], ["Chile"])
        assert np.isnan(got[0])

    def test_empty_lookup_is_all_nan(self):
        got = pr.conc_for({}, ["Concentrate"], ["Chile"])
        assert np.isnan(got[0])

    def test_accepts_pandas_series(self):
        got = pr.conc_for(self.LOOKUP,
                          pd.Series(["Concentrate", "Cathode"]),
                          pd.Series(["Chile", "Japan"]))
        assert list(got) == [0.32, 0.9975]
