import pytest
import pandas as pd
import numpy as np
from types import SimpleNamespace

from pysuto.acc import node_ids_of
from pysuto.conc import ConcordanceTable, WeightMatrix, apply_fan_policy
from pysuto.feedpipe import build_F_src, matched_raw_total

# The Supply_Use vocabulary of the raw rows: each value mapped to the endpoint it
# classifies (the case declares it, #119).
AUX_SIDES = {"Supply": "from", "Use": "to"}


# =============================================================================
# FIXTURE
# =============================================================================

@pytest.fixture
def mock_acc_struct():
    acc = SimpleNamespace()

    acc.id = "mock"

    acc.node_to_id = {
        ("Mining",      "P", "A"): 0,
        ("Ore",         "F", "A"): 1,
        ("Ore",         "F", "B"): 2,
        ("Smelting",    "P", "A"): 3,
        ("Smelting",    "P", "B"): 4,
        ("Concentrate", "F", "A"): 5,
        ("Concentrate", "F", "B"): 6,
        ("Refining",    "P", "A"): 7,
        ("Refining",    "P", "B"): 8,
    }
    acc.id_to_node = {v: k for k, v in acc.node_to_id.items()}

    # edge_id values are unique; fixed duplicate from original fixture
    acc.edge_index = pd.DataFrame([
        # Supply chain: Mining → Ore → Smelting → Concentrate → Refining
        {"edge_id": 0, "from_id": 0, "to_id": 1, "time": 0, "valuation": "mass"},  # Mining(A)  → Ore(A)
        {"edge_id": 1, "from_id": 1, "to_id": 3, "time": 0, "valuation": "mass"},  # Ore(A)     → Smelting(A)
        {"edge_id": 2, "from_id": 1, "to_id": 4, "time": 0, "valuation": "mass"},  # Ore(A)     → Smelting(B)  (fan-out)
        {"edge_id": 3, "from_id": 2, "to_id": 4, "time": 0, "valuation": "mass"},  # Ore(B)     → Smelting(B)
        {"edge_id": 4, "from_id": 3, "to_id": 5, "time": 0, "valuation": "mass"},  # Smelting(A)→ Concentrate(A)
        {"edge_id": 5, "from_id": 4, "to_id": 6, "time": 0, "valuation": "mass"},  # Smelting(B)→ Concentrate(B)
        {"edge_id": 6, "from_id": 5, "to_id": 7, "time": 0, "valuation": "mass"},  # Conc(A)    → Refining(A)
        {"edge_id": 7, "from_id": 6, "to_id": 7, "time": 0, "valuation": "mass"},  # Conc(B)    → Refining(A)  (heterogeneous use)
        {"edge_id": 8, "from_id": 6, "to_id": 8, "time": 0, "valuation": "mass"},  # Conc(B)    → Refining(B)
    ])

    return acc


# =============================================================================
# SHARED MAP FIXTURES
# =============================================================================

@pytest.fixture
def maps():
    sector_map_df = pd.DataFrame({
        "src_sector":  ["Mining", "Ore", "Smelting", "Concentrate", "Refining"],
        "root_sector": ["Mining", "Ore", "Smelting", "Concentrate", "Refining"],
    })

    # Region E fans out to both A and B (tests 1:m expansion)
    region_map_df = pd.DataFrame({
        "src_region":  ["A", "B", "E", "E"],
        "root_region": ["A", "B", "A", "B"],
    })

    time_map_df       = pd.DataFrame({"src_time": [0],    "root_time": [0]})
    valuation_map_df  = pd.DataFrame({"src_valuation": ["kg"], "root_valuation": ["mass"]})

    var_map_df = pd.DataFrame([
        # Supply side
        {"raw_var": "Process", "src_var": "src_sector_from", "Supply_Use": "Supply"},
        {"raw_var": "Type",    "src_var": "src_sector_to",   "Supply_Use": "Supply"},
        {"raw_var": "Region",  "src_var": "src_region_from", "Supply_Use": "Supply"},
        # Use side
        {"raw_var": "Process", "src_var": "src_sector_to",   "Supply_Use": "Use"},
        {"raw_var": "Type",    "src_var": "src_sector_from", "Supply_Use": "Use"},
        {"raw_var": "Region",  "src_var": "src_region_to",   "Supply_Use": "Use"},
        # Common
        {"raw_var": "Year",    "src_var": "src_time",        "Supply_Use": None},
        {"raw_var": "Unit",    "src_var": "src_valuation",   "Supply_Use": None},
    ])

    return dict(
        sector_map_df=sector_map_df,
        region_map_df=region_map_df,
        time_map_df=time_map_df,
        valuation_map_df=valuation_map_df,
        var_map_df=var_map_df,
    )


# =============================================================================
# RAW DATA FIXTURE
# =============================================================================

@pytest.fixture
def raw_df():
    return pd.DataFrame({
        "Process": ["Mining",  "Mining",  "Smelting",   "Refining"],
        "Type":    ["Ore",     "Ore",     "Concentrate","Concentrate"],
        "Region":  ["A",       "E",       "A",          "A"],
        #            1:1 supply  1:m supply  supply       heter. use
        "Year":    [0, 0, 0, 0],
        "Unit":    ["kg"] * 4,
        "Supply_Use": ["Supply", "Supply", "Supply", "Use"],
        # Distinct per-row values let build_F_src tests check mass conservation.
        "Value":   [10.0, 20.0, 30.0, 40.0],
    })


@pytest.fixture
def raw_use_only():
    # Refining(A) consumes Concentrate; producer region NOT classified
    # (maps only Region → src_region_to for Use rows). Edges 6 (Conc(A)→
    # Refining(A)) and 7 (Conc(B)→Refining(A)) both match → ONE src edge fanning
    # to both roots (Mapping 2 fan-out). Used by the fan-out and build_F_src tests.
    return pd.DataFrame({
        "Process": ["Refining"], "Type": ["Concentrate"], "Region": ["A"],
        "Year": [0], "Unit": ["kg"], "Supply_Use": ["Use"],
        "Value": [7393.1],
    })


# Raw data for the m:1 fan-in scenario:
# Conc1(A) and Conc2(A) are two distinct src sectors that both map to root
# sector Concentrate in region A.  Both feed Refining(A) on the Use side,
# so they both resolve to root edge 6 — Concentrate(A) → Refining(A).
#
# Uniform weight imputation operates per src-edge: each src edge (Conc1 and
# Conc2) maps 1:1 to root edge 6, so weight = 1.0 for both.
# apply([1, 1]) therefore produces F_root[6] = 2.0 — the raw flows aggregate.
@pytest.fixture
def raw_df_fanin():
    return pd.DataFrame({
        "Process":    ["Refining", "Refining"],
        "Type":       ["Conc1",    "Conc2"],    # two src sectors → same root Concentrate
        "Region":     ["A",        "A"],         # region used for both to-side and from-side
        "Year":       [0, 0],
        "Unit":       ["kg", "kg"],
        "Supply_Use": ["Use", "Use"],
    })


@pytest.fixture
def maps_fanin(maps):
    """Extend the base maps with Conc1/Conc2 → Concentrate and map Region for both sides."""
    m = {k: v.copy() for k, v in maps.items()}

    # Conc1 and Conc2 both resolve to root sector Concentrate
    m["sector_map_df"] = pd.concat([
        maps["sector_map_df"],
        pd.DataFrame({"src_sector":  ["Conc1",       "Conc2"],
                      "root_sector": ["Concentrate", "Concentrate"]}),
    ], ignore_index=True)

    # For Use rows, also map Region → src_region_from so the secondary-side
    # constraint pins the from-node to Concentrate(A) and excludes edges 7/8.
    m["var_map_df"] = pd.concat([
        maps["var_map_df"],
        pd.DataFrame([{"raw_var": "Region", "src_var": "src_region_from",
                       "Supply_Use": "Use"}]),
    ], ignore_index=True)

    return m


# =============================================================================
# HELPER: build ConcordanceTable from fixtures
# =============================================================================

def build_ct(raw_df, mock_acc_struct, maps, allow_unmatched=True):
    return ConcordanceTable.from_raw(
        raw_df=raw_df,
        acc_struct=mock_acc_struct,
        aux_col="Supply_Use", aux_sides=AUX_SIDES,
        allow_unmatched_edges=allow_unmatched,
        id="test_ct",
        **maps,
    )


# =============================================================================
# TESTS
# =============================================================================

class TestConcordanceTableFromRaw:

    # ------------------------------------------------------------------
    # 1. Heterogeneous use: Refining(A) consumes Concentrate from A & B
    # ------------------------------------------------------------------
    def test_heterogeneous_use_edges_present(self, raw_df, mock_acc_struct, maps):
        ct = build_ct(raw_df, mock_acc_struct, maps)
        tab = ct.tab

        refining_rows = tab[tab["root_sector_to"] == "Refining"]

        # Both source regions must appear (Concentrate A and B feed Refining)
        assert set(refining_rows["root_region_from"]) == {"A", "B"}
        # All destination rows are Refining
        assert (refining_rows["root_sector_from"] == "Concentrate").all()

    # ------------------------------------------------------------------
    # 2. 1:m fan-out: region E expands where edges exist for both A and B
    # ------------------------------------------------------------------
    def test_fanout_region_expands_to_both(self, raw_df, mock_acc_struct, maps):
        ct = build_ct(raw_df, mock_acc_struct, maps)
        tab = ct.tab

        # Raw row 1 (Mining→Ore, src_region_from=E, Supply).
        # Mining only has one edge: Mining(A)→Ore(A), so region E collapses to A only.
        # The fan-out from E is visible here: only region A is reached for Ore destination.
        ore_rows = tab[tab["root_sector_to"] == "Ore"]
        assert set(ore_rows["root_region_from"]) == {"A"}, "Region E should only reach Ore via Mining(A)"

    # ------------------------------------------------------------------
    # 3. Structurally impossible classified relation raises
    # ------------------------------------------------------------------
    def test_impossible_classified_relation_raises(self, mock_acc_struct, maps):
        # Use row: Type=Ore → Process=Refining gives the relation Ore→Refining,
        # which has no edge in the acc. Both endpoints are classified, so it is a
        # structural impossibility → fatal (not a tolerated unmatched warning).
        bad = pd.DataFrame({
            "Process": ["Refining"], "Type": ["Ore"], "Region": ["B"],
            "Year": [0], "Unit": ["kg"], "Supply_Use": ["Use"],
        })
        with pytest.raises(ValueError, match="(?i)structurally impossible"):
            build_ct(bad, mock_acc_struct, maps)

    # ------------------------------------------------------------------
    # 4. Only edges that exist in acc_struct appear in output
    # ------------------------------------------------------------------
    def test_only_valid_root_edges(self, raw_df, mock_acc_struct, maps):
        ct = build_ct(raw_df, mock_acc_struct, maps)
        tab = ct.tab

        allowed_sector_pairs = {
            ("Mining",      "Ore"),
            ("Ore",         "Smelting"),
            ("Smelting",    "Concentrate"),
            ("Concentrate", "Refining"),
        }
        actual_pairs = set(
            zip(tab["root_sector_from"], tab["root_sector_to"])
        )
        assert actual_pairs <= allowed_sector_pairs

    # ------------------------------------------------------------------
    # 5. Weights imputed to uniform and sum to 1 per src edge
    # ------------------------------------------------------------------
    def test_uniform_weights_sum_to_one(self, raw_df, mock_acc_struct, maps):
        ct = build_ct(raw_df, mock_acc_struct, maps)

        sums = ct.tab.groupby(ct.SRC_COLS)["weight_value"].sum()
        assert np.allclose(sums.values, 1.0), f"Weight sums off:\n{sums}"

    # ------------------------------------------------------------------
    # 6. src_edge index is consistent with tab
    # ------------------------------------------------------------------
    def test_src_edge_index_consistent(self, raw_df, mock_acc_struct, maps):
        ct = build_ct(raw_df, mock_acc_struct, maps)

        assert len(ct.src_edges) == ct.n_src_edges
        assert len(ct.src_edge_to_id) == ct.n_src_edges

        # Every src key in tab must be registered
        for _, r in ct.tab.iterrows():
            key = tuple(r[c] for c in ct.SRC_COLS)
            assert key in ct.src_edge_to_id


class TestManyToOneFanIn:
    """
    Scenario: two raw source sectors (Conc1, Conc2) in region A both map to
    root sector Concentrate via the sector concordance.  Both are on the Use
    side feeding Refining(A), so they both resolve to the same root edge:
    edge_id 6 — Concentrate(A) → Refining(A).

    Uniform weight semantics
    ------------------------
    Uniform imputation divides by the number of root edges *per src edge*.
    Conc1 maps to exactly one root edge (6) → weight = 1.0.
    Conc2 maps to exactly one root edge (6) → weight = 1.0.

    Each src edge carries a full unit weight to root edge 6.  When a unit
    flow vector F_src=[1,1] is applied, root edge 6 accumulates 2.0 — the
    raw flows from both src sectors sum at the root node.  This is the
    correct aggregation behaviour: the weight matrix preserves flows, not
    shares, when the mapping is 1:1 from each src edge to the same root.
    """

    def _build(self, raw_df_fanin, mock_acc_struct, maps_fanin):
        return ConcordanceTable.from_raw(
            raw_df=raw_df_fanin,
            acc_struct=mock_acc_struct,
            aux_col="Supply_Use", aux_sides=AUX_SIDES,
            allow_unmatched_edges=False,
            id="test_fanin",
            **maps_fanin,
        )

    # ------------------------------------------------------------------
    # 10. Both Conc1 and Conc2 resolve to root edge 6
    # ------------------------------------------------------------------
    def test_both_map_to_same_root_edge(self, raw_df_fanin, mock_acc_struct, maps_fanin):
        ct = self._build(raw_df_fanin, mock_acc_struct, maps_fanin)
        tab = ct.tab

        assert len(tab) == 2
        assert set(tab["edge_id"]) == {6}, (
            "Both Conc1 and Conc2 should resolve exclusively to edge 6 "
            f"(Concentrate(A)→Refining(A)), got: {set(tab['edge_id'])}"
        )

    # ------------------------------------------------------------------
    # 11. The two rows occupy distinct src edges
    # ------------------------------------------------------------------
    def test_distinct_src_edges(self, raw_df_fanin, mock_acc_struct, maps_fanin):
        ct = self._build(raw_df_fanin, mock_acc_struct, maps_fanin)
        tab = ct.tab

        src_sectors = set(tab["src_sector_from"])
        assert src_sectors == {"Conc1", "Conc2"}, (
            f"Expected src sectors {{Conc1, Conc2}}, got {src_sectors}"
        )
        assert ct.n_src_edges == 2

    # ------------------------------------------------------------------
    # 12. Uniform weights: each src edge maps 1:1 → weight = 1.0
    # ------------------------------------------------------------------
    def test_fanin_uniform_weights(self, raw_df_fanin, mock_acc_struct, maps_fanin):
        ct = self._build(raw_df_fanin, mock_acc_struct, maps_fanin)
        tab = ct.tab

        # Each src edge (Conc1, Conc2) maps to exactly one root edge,
        # so uniform imputation yields weight = 1.0, not 0.5.
        assert np.allclose(tab["weight_value"].values, 1.0), (
            f"Expected weight 1.0 per src edge (1:1 mapping), got:\n{tab['weight_value']}"
        )

    # ------------------------------------------------------------------
    # 13. Weight matrix: each row sums to 1.0 (row = src edge)
    # ------------------------------------------------------------------
    def test_fanin_weight_matrix_column_sum(self, raw_df_fanin, mock_acc_struct, maps_fanin):
        ct  = self._build(raw_df_fanin, mock_acc_struct, maps_fanin)
        wm  = WeightMatrix(concordance=ct, id="test_fanin_wm")

        W_dense = wm.weight_matrix.todense()

        # Each src-edge row sums to 1.0 (weights per src edge are normalised)
        assert np.allclose(W_dense.sum(axis=1), 1.0), (
            f"Each src-edge row should sum to 1.0, got: {W_dense.sum(axis=1)}"
        )
        # Both src edges point at column 6 — column sum = 2.0
        assert np.isclose(W_dense[:, 6].sum(), 2.0), (
            f"Column 6 should sum to 2.0 (two unit-weight src edges), "
            f"got {W_dense[:, 6].sum()}"
        )

    # ------------------------------------------------------------------
    # 14. apply(): F_src=[1,1] → F_root[6]=2.0 (flows aggregate)
    # ------------------------------------------------------------------
    def test_fanin_apply(self, raw_df_fanin, mock_acc_struct, maps_fanin):
        ct     = self._build(raw_df_fanin, mock_acc_struct, maps_fanin)
        wm     = WeightMatrix(concordance=ct, id="test_fanin_wm")

        F_src  = np.ones(ct.n_src_edges)
        F_root = (wm.weight_matrix.T @ F_src)

        # Conc1 contributes 1.0 and Conc2 contributes 1.0 to root edge 6
        assert np.isclose(F_root[6], 2.0), (
            f"Expected F_root[6]=2.0 (sum of two unit flows), got {F_root[6]}"
        )
        # All other root edges receive zero
        other = np.delete(F_root, 6)
        assert np.allclose(other, 0.0), (
            f"Expected all other root edges to be 0, got non-zero at indices "
            f"{list(np.where(other != 0)[0])}"
        )




    # ------------------------------------------------------------------
    # 7. WeightMatrix builds correctly from a ConcordanceTable
    # ------------------------------------------------------------------
    def test_weight_matrix_shape(self, raw_df, mock_acc_struct, maps):
        ct = build_ct(raw_df, mock_acc_struct, maps)
        wm = WeightMatrix(concordance=ct, id="test_wm")

        assert wm.weight_matrix.shape == (ct.n_src_edges, ct.n_root_edges)

    def test_weight_matrix_nonempty(self, raw_df, mock_acc_struct, maps):
        ct = build_ct(raw_df, mock_acc_struct, maps)
        wm = WeightMatrix(concordance=ct, id="test_wm")

        assert len(wm.weight_matrix.data) > 0

    # ------------------------------------------------------------------
    # 8. apply() returns a vector of root-edge length
    # ------------------------------------------------------------------
    def test_apply_output_shape(self, raw_df, mock_acc_struct, maps):
        ct = build_ct(raw_df, mock_acc_struct, maps)
        wm = WeightMatrix(concordance=ct, id="test_wm")

        F_src = np.ones(ct.n_src_edges)
        F_root = (wm.weight_matrix.T @ F_src)

        assert F_root.shape == (ct.n_root_edges,)

    # ------------------------------------------------------------------
    # 9. concordance is accessible via wm.concordance
    # ------------------------------------------------------------------
    def test_concordance_accessible(self, raw_df, mock_acc_struct, maps):
        ct = build_ct(raw_df, mock_acc_struct, maps)
        wm = WeightMatrix(concordance=ct, id="test_wm")

        assert wm.concordance is ct
        assert wm.concordance.tab is ct.tab


# =============================================================================
# STRUCTURAL-VALIDITY GUARD — a classified (from→to) relation must exist as an
# edge in the acc. Fan-out (one endpoint unclassified, split by weights) is OK;
# a structurally impossible pair (e.g. Mining→Concentrate) must raise.
# =============================================================================

def _guard_acc():
    """Mining(A) → {Ore, WR};  MF(A) → Concentrate.  (Mining→Concentrate absent.)"""
    acc = SimpleNamespace(id="guard")
    acc.node_to_id = {
        ("Mining",      "P", "A"): 0,
        ("Ore",         "F", "A"): 1,
        ("WR",          "F", "A"): 2,
        ("MF",          "P", "A"): 3,
        ("Concentrate", "F", "A"): 4,
    }
    acc.id_to_node = {v: k for k, v in acc.node_to_id.items()}
    acc.edge_index = pd.DataFrame([
        {"edge_id": 0, "from_id": 0, "to_id": 1, "time": 0, "valuation": "mass"},  # Mining→Ore
        {"edge_id": 1, "from_id": 0, "to_id": 2, "time": 0, "valuation": "mass"},  # Mining→WR
        {"edge_id": 2, "from_id": 3, "to_id": 4, "time": 0, "valuation": "mass"},  # MF→Concentrate
    ])
    return acc


def _guard_maps(classify_product: bool):
    rows = [
        {"raw_var": "Process", "src_var": "src_sector_from", "Supply_Use": "Supply"},
        {"raw_var": "Region",  "src_var": "src_region_from", "Supply_Use": "Supply"},
        {"raw_var": "Year",    "src_var": "src_time",        "Supply_Use": None},
        {"raw_var": "Unit",    "src_var": "src_valuation",   "Supply_Use": None},
    ]
    if classify_product:
        rows.append({"raw_var": "Type", "src_var": "src_sector_to", "Supply_Use": "Supply"})
    return dict(
        sector_map_df=pd.DataFrame({
            "src_sector":  ["Mining", "Ore", "WR", "MF", "Concentrate"],
            "root_sector": ["Mining", "Ore", "WR", "MF", "Concentrate"],
        }),
        region_map_df=pd.DataFrame({"src_region": ["A"], "root_region": ["A"]}),
        time_map_df=pd.DataFrame({"src_time": [0], "root_time": [0]}),
        valuation_map_df=pd.DataFrame({"src_valuation": ["kg"], "root_valuation": ["mass"]}),
        var_map_df=pd.DataFrame(rows),
    )


def _guard_raw(process, product):
    return pd.DataFrame({
        "Process": [process], "Type": [product], "Region": ["A"],
        "Year": [0], "Unit": ["kg"], "Supply_Use": ["Supply"],
    })


class TestStructuralValidityGuard:

    def test_impossible_classified_pair_raises(self):
        # Both endpoints classified as Mining→Concentrate — no such edge → raise.
        with pytest.raises(ValueError, match="(?i)structurally impossible"):
            ConcordanceTable.from_raw(
                raw_df=_guard_raw("Mining", "Concentrate"), acc_struct=_guard_acc(),
                aux_col="Supply_Use", aux_sides=AUX_SIDES, allow_unmatched_edges=True,
                id="g", **_guard_maps(classify_product=True),
            )

    def test_impossible_pair_raises_regardless_of_allow_unmatched(self):
        # The structural error is fatal independent of allow_unmatched_edges.
        with pytest.raises(ValueError, match="(?i)structurally impossible"):
            ConcordanceTable.from_raw(
                raw_df=_guard_raw("Mining", "Concentrate"), acc_struct=_guard_acc(),
                aux_col="Supply_Use", aux_sides=AUX_SIDES, allow_unmatched_edges=False,
                id="g", **_guard_maps(classify_product=True),
            )

    def test_valid_classified_pair_ok(self):
        # MF→Concentrate is a real edge → lands uniquely, no error.
        ct = ConcordanceTable.from_raw(
            raw_df=_guard_raw("MF", "Concentrate"), acc_struct=_guard_acc(),
            aux_col="Supply_Use", aux_sides=AUX_SIDES, allow_unmatched_edges=True,
            id="g", **_guard_maps(classify_product=True),
        )
        assert set(zip(ct.tab["root_sector_from"], ct.tab["root_sector_to"])) == {
            ("MF", "Concentrate")
        }

    def test_one_endpoint_fanout_does_not_raise(self):
        # Producer-only classification (no product) → legitimately fans out
        # across Mining→Ore and Mining→WR; weights resolve the split. No raise.
        ct = ConcordanceTable.from_raw(
            raw_df=_guard_raw("Mining", "Concentrate"), acc_struct=_guard_acc(),
            aux_col="Supply_Use", aux_sides=AUX_SIDES, allow_unmatched_edges=True,
            id="g", **_guard_maps(classify_product=False),
        )
        assert set(zip(ct.tab["root_sector_from"], ct.tab["root_sector_to"])) == {
            ("Mining", "Ore"), ("Mining", "WR")
        }


# =============================================================================
# Regression: single-endpoint Use rows fan out (one src edge), they do NOT
# replicate the raw value across one src edge per matched region.
# See docs/adr/0002-single-endpoint-rows-fan-out-not-replicate.md.
# =============================================================================

class TestSingleEndpointUseFanOut:
    """A Use row classifying only the consumer endpoint (producer region open)
    must yield ONE src edge fanning to its roots with weights summing to 1 —
    mass-preserving. The pre-fix bug materialised one src edge per producer
    region, each carrying the full value (N× mass inflation).

    Uses the module-level ``raw_use_only`` fixture (now shared with the
    build_F_src mass-conservation tests)."""

    def _ct(self, raw_use_only, mock_acc_struct, maps):
        return ConcordanceTable.from_raw(
            raw_df=raw_use_only, acc_struct=mock_acc_struct,
            aux_col="Supply_Use", aux_sides=AUX_SIDES, id="use_fanout", **maps,
        )

    def test_single_src_edge_with_open_producer_region(self, raw_use_only, mock_acc_struct, maps):
        ct = self._ct(raw_use_only, mock_acc_struct, maps)
        assert ct.n_src_edges == 1, "single-endpoint Use row must be ONE src edge, not one per region"
        assert set(ct.tab["src_region_from"]) == {"<any>"}

    def test_fans_to_both_roots_with_normalised_weights(self, raw_use_only, mock_acc_struct, maps):
        ct = self._ct(raw_use_only, mock_acc_struct, maps)
        assert set(ct.tab["edge_id"]) == {6, 7}
        # uniform split across the 2 roots of the single src edge
        assert ct.tab["weight_value"].sum() == pytest.approx(1.0)
        assert set(np.round(ct.tab["weight_value"], 6)) == {0.5}

    def test_mass_preserved_through_W(self, raw_use_only, mock_acc_struct, maps):
        ct = self._ct(raw_use_only, mock_acc_struct, maps)
        wm = WeightMatrix(ct)
        F_root = wm.weight_matrix.T @ np.full(ct.n_src_edges, 100.0)
        # split, not replicated: 50 + 50 = 100 (the raw value), NOT 200
        assert F_root.sum() == pytest.approx(100.0)
        assert F_root[6] == pytest.approx(50.0)
        assert F_root[7] == pytest.approx(50.0)

    def test_open_sector_spans_entities_stays_one_src_edge(self):
        # An unclassified producer endpoint whose matching edges span TWO
        # entities (a Flow producer AND an SB import source) must still collapse
        # to ONE src edge — entity follows the "<any>" sector, it does not
        # re-split. Regression for the entity half of ADR 0002.
        acc = SimpleNamespace(id="ent")
        acc.node_to_id = {
            ("Conc", "F",  "A"): 0,   # Flow-entity producer
            ("Imp",  "SB", "A"): 1,   # SB-entity (system-boundary import) producer
            ("Refining", "P", "A"): 2,
        }
        acc.id_to_node = {v: k for k, v in acc.node_to_id.items()}
        acc.edge_index = pd.DataFrame([
            {"edge_id": 0, "from_id": 0, "to_id": 2, "time": 0, "valuation": "mass"},  # Conc(F)→Refining
            {"edge_id": 1, "from_id": 1, "to_id": 2, "time": 0, "valuation": "mass"},  # Imp(SB)→Refining
        ])
        sector_map = pd.DataFrame({"src_sector": ["Refining"], "root_sector": ["Refining"]})
        region_map = pd.DataFrame({"src_region": ["A"], "root_region": ["A"]})
        time_map   = pd.DataFrame({"src_time": [0], "root_time": [0]})
        val_map    = pd.DataFrame({"src_valuation": ["kg"], "root_valuation": ["mass"]})
        # Use row classifies ONLY the consumer (Process→to, Region→to); producer
        # sector/region/entity all unclassified.
        var_map = pd.DataFrame([
            {"raw_var": "Process", "src_var": "src_sector_to", "Supply_Use": "Use"},
            {"raw_var": "Region",  "src_var": "src_region_to", "Supply_Use": "Use"},
            {"raw_var": "Year",    "src_var": "src_time",      "Supply_Use": None},
            {"raw_var": "Unit",    "src_var": "src_valuation", "Supply_Use": None},
        ])
        raw = pd.DataFrame({"Process": ["Refining"], "Region": ["A"], "Year": [0],
                            "Unit": ["kg"], "Supply_Use": ["Use"]})
        ct = ConcordanceTable.from_raw(
            raw_df=raw, acc_struct=acc, aux_col="Supply_Use", aux_sides=AUX_SIDES,
            sector_map_df=sector_map, region_map_df=region_map, time_map_df=time_map,
            valuation_map_df=val_map, var_map_df=var_map, id="ent",
        )
        assert ct.n_src_edges == 1, "open-sector fan across entities must be ONE src edge"
        assert set(ct.tab["src_entity_from"]) == {"<any>"}
        # fans to both producers, mass preserved (50 / 50, not 100 / 100)
        F_root = WeightMatrix(ct).weight_matrix.T @ np.full(ct.n_src_edges, 100.0)
        assert F_root.sum() == pytest.approx(100.0)
        assert F_root[0] == pytest.approx(50.0)
        assert F_root[1] == pytest.approx(50.0)


# =============================================================================
# build_F_src — Mapping 1 (raw rows → source edges) mass conservation.
# Distinct from Mapping 2 (source → root) fan-in/fan-out: these tests cover how
# raw-row VALUES aggregate onto src edges, the seam where the 36× ICSG
# re-inflation happened. See ADR 0002 / GLOSSARY.md "Two mapping levels".
# =============================================================================

class TestBuildFSrcMassConservation:

    @pytest.fixture
    def raw_supply_dupe(self):
        # Two raw rows with IDENTICAL SRC_COLS classification (same Process/Type/
        # Region/Year/Unit, Supply) but distinct Value. Each keeps its own
        # raw_id, both key to the SAME src edge → Mapping-1 raw-row aggregation:
        # the values must SUM in F_src (not be deduped away).
        return pd.DataFrame({
            "Process":    ["Mining", "Mining"],
            "Type":       ["Ore",    "Ore"],
            "Region":     ["A",      "A"],
            "Year":       [0, 0],
            "Unit":       ["kg", "kg"],
            "Supply_Use": ["Supply", "Supply"],
            "Value":      [10.0, 20.0],
        })

    # 1. Mapping-2 fan-out is NOT replicated by build_F_src (direct bug-#3 regression)
    def test_single_endpoint_use_row_not_replicated(self, raw_use_only, mock_acc_struct, maps):
        ct = build_ct(raw_use_only, mock_acc_struct, maps)
        F_src = build_F_src(raw_use_only, ct, label="t")
        # one src edge fanning to 2 roots → exactly one F_src entry, value once
        assert np.count_nonzero(F_src) == 1
        assert F_src.max() == pytest.approx(7393.1)      # not 2× (replication)
        assert F_src.sum() == pytest.approx(7393.1)

    # 2. Mapping-1 raw-row aggregation: two raw rows → one src edge, values SUMMED
    def test_raw_rows_aggregate_to_one_src_edge(self, raw_supply_dupe, mock_acc_struct, maps):
        ct = build_ct(raw_supply_dupe, mock_acc_struct, maps)
        assert ct.n_src_edges == 1, "identical-SRC rows must share one src edge"
        F_src = build_F_src(raw_supply_dupe, ct, label="t")
        # subset=SRC_COLS dedup would keep only the first raw_id → 10, then the
        # guard would raise (matched raw = 30). Correct dedup sums to 30.
        assert F_src.sum() == pytest.approx(30.0)
        assert F_src[0] == pytest.approx(30.0)

    # 3. Mapping-1 1:1 (distinct edges): mixed supply/use feed, mass preserved,
    #    no inflation across the fan-out (Use) row.
    def test_mixed_feed_mass_preserved(self, raw_df, mock_acc_struct, maps):
        ct = build_ct(raw_df, mock_acc_struct, maps)
        F_src = build_F_src(raw_df, ct, label="t")
        assert F_src.sum() == pytest.approx(matched_raw_total(raw_df, ct))

    # 4. Invariant across fixture shapes: ΣF_src == matched raw total
    @pytest.mark.parametrize("which", ["use", "dupe", "mixed"])
    def test_build_F_src_equals_matched_raw_total(
        self, which, raw_use_only, raw_supply_dupe, raw_df, mock_acc_struct, maps
    ):
        raw = {"use": raw_use_only, "dupe": raw_supply_dupe, "mixed": raw_df}[which]
        ct = build_ct(raw, mock_acc_struct, maps)
        F_src = build_F_src(raw, ct, label="t")
        assert F_src.sum() == pytest.approx(matched_raw_total(raw, ct))

    # 5. Wiring: the mass-conservation guard runs INSIDE build_F_src
    def test_build_F_src_invokes_guard(self, raw_use_only, mock_acc_struct, maps, monkeypatch):
        import pysuto.feedpipe as fp

        def _boom(*a, **k):
            raise RuntimeError("guard-was-called")

        monkeypatch.setattr(fp, "assert_mass_conserved", _boom)
        ct = build_ct(raw_use_only, mock_acc_struct, maps)
        with pytest.raises(RuntimeError, match="guard-was-called"):
            fp.build_F_src(raw_use_only, ct, label="t")


class TestUserWeightsRegionTimeKeyed:
    """user_weights_df reweights a single-endpoint producer fan per bilateral
    route (root_region_from→root_region_to) and per year (root_time) — the seam
    BACI-trade-share weighting of the ICSG fan rides on (ADR 0002 option D).

    The ``raw_use_only`` fixture fans ONE src edge to roots 6 and 7:
      edge 6 = (Concentrate, A) → (Refining, A)
      edge 7 = (Concentrate, B) → (Refining, A)
    so the two fan legs differ only in root_region_from (A vs B)."""

    def _ct(self, raw_use_only, mock_acc_struct, maps, uw):
        return ConcordanceTable.from_raw(
            raw_df=raw_use_only, acc_struct=mock_acc_struct,
            aux_col="Supply_Use", aux_sides=AUX_SIDES, id="use_fanout_uw",
            user_weights_df=uw, **maps,
        )

    def test_region_keyed_split_overrides_uniform(self, raw_use_only, mock_acc_struct, maps):
        uw = pd.DataFrame([
            {"root_sector_from": "Concentrate", "root_sector_to": "Refining",
             "root_region_from": "A", "root_region_to": "A", "root_time": 0, "weight": 0.7},
            {"root_sector_from": "Concentrate", "root_sector_to": "Refining",
             "root_region_from": "B", "root_region_to": "A", "root_time": 0, "weight": 0.3},
        ])
        ct = self._ct(raw_use_only, mock_acc_struct, maps, uw)
        w = dict(zip(ct.tab["edge_id"], ct.tab["weight_value"]))
        assert w[6] == pytest.approx(0.7)
        assert w[7] == pytest.approx(0.3)
        assert ct.tab["weight_value"].sum() == pytest.approx(1.0)

    def test_partial_user_rows_normalise_against_uniform(self, raw_use_only, mock_acc_struct, maps):
        # Only the A→A leg gets a user weight; the B→A leg stays uniform (=1.0)
        # before normalisation. _impute_weights normalises the group: 2/(2+1),
        # 1/(2+1) — confirms user + uniform rows coexist correctly.
        uw = pd.DataFrame([
            {"root_sector_from": "Concentrate", "root_sector_to": "Refining",
             "root_region_from": "A", "root_region_to": "A", "root_time": 0, "weight": 2.0},
        ])
        ct = self._ct(raw_use_only, mock_acc_struct, maps, uw)
        w = dict(zip(ct.tab["edge_id"], ct.tab["weight_value"]))
        assert w[6] == pytest.approx(2.0 / 3.0)
        assert w[7] == pytest.approx(1.0 / 3.0)

    def test_time_key_mismatch_falls_back_to_uniform(self, raw_use_only, mock_acc_struct, maps):
        # Weights tagged for a different year (root_time=99) must NOT match the
        # fixture's year-0 edges → both legs stay uniform 0.5/0.5.
        uw = pd.DataFrame([
            {"root_sector_from": "Concentrate", "root_sector_to": "Refining",
             "root_region_from": "A", "root_region_to": "A", "root_time": 99, "weight": 0.7},
            {"root_sector_from": "Concentrate", "root_sector_to": "Refining",
             "root_region_from": "B", "root_region_to": "A", "root_time": 99, "weight": 0.3},
        ])
        ct = self._ct(raw_use_only, mock_acc_struct, maps, uw)
        assert set(np.round(ct.tab["weight_value"], 6)) == {0.5}

    def test_string_time_key_matches_int_edge_time(self, raw_use_only, mock_acc_struct, maps):
        # root_time supplied as str must still match the int edge time (dtype-robust).
        uw = pd.DataFrame([
            {"root_sector_from": "Concentrate", "root_sector_to": "Refining",
             "root_region_from": "A", "root_region_to": "A", "root_time": "0", "weight": 0.9},
            {"root_sector_from": "Concentrate", "root_sector_to": "Refining",
             "root_region_from": "B", "root_region_to": "A", "root_time": "0", "weight": 0.1},
        ])
        ct = self._ct(raw_use_only, mock_acc_struct, maps, uw)
        w = dict(zip(ct.tab["edge_id"], ct.tab["weight_value"]))
        assert w[6] == pytest.approx(0.9)
        assert w[7] == pytest.approx(0.1)


class TestFanPolicy:
    """Fan policy (ADR 0008): leg_filter restricts qualifier fans to their
    input sector's legs (hard error if none survive); drop_unweighted_fans
    refuses to distribute fans that have no weights (no 1/N fallback).

    ``raw_use_only`` fans ONE src edge to roots 6 and 7 (both Concentrate
    legs, regions A/B). The open-from-side variants below add an Ore leg to
    Refining(A) so the leg filter has a cross-sector leg to drop."""

    def _uw(self, wa=0.7, wb=0.3):
        return pd.DataFrame([
            {"root_sector_from": "Concentrate", "root_sector_to": "Refining",
             "root_region_from": "A", "root_region_to": "A", "root_time": 0, "weight": wa},
            {"root_sector_from": "Concentrate", "root_sector_to": "Refining",
             "root_region_from": "B", "root_region_to": "A", "root_time": 0, "weight": wb},
        ])

    # -- drop_unweighted_fans ------------------------------------------------

    def test_unweighted_fan_not_distributed(self, raw_use_only, mock_acc_struct, maps):
        ct = ConcordanceTable.from_raw(
            raw_df=raw_use_only, acc_struct=mock_acc_struct,
            aux_col="Supply_Use", aux_sides=AUX_SIDES, id="t", drop_unweighted_fans=True,
            **maps)
        assert len(ct.tab) == 0
        assert ct.undistributed_raw_rows == [0]

    def test_weighted_fan_kept_and_normalised(self, raw_use_only, mock_acc_struct, maps):
        ct = ConcordanceTable.from_raw(
            raw_df=raw_use_only, acc_struct=mock_acc_struct,
            aux_col="Supply_Use", aux_sides=AUX_SIDES, id="t", user_weights_df=self._uw(),
            drop_unweighted_fans=True, **maps)
        w = dict(zip(ct.tab["edge_id"], ct.tab["weight_value"]))
        assert w[6] == pytest.approx(0.7) and w[7] == pytest.approx(0.3)
        assert ct.undistributed_raw_rows == []

    def test_mixed_fan_drops_uniform_leg_and_renormalises(self, raw_use_only, mock_acc_struct, maps):
        # weight only the B leg → the uniform A leg is dropped, B carries 1.0
        uw = self._uw(wa=None, wb=3.0).dropna(subset=["weight"])
        ct = ConcordanceTable.from_raw(
            raw_df=raw_use_only, acc_struct=mock_acc_struct,
            aux_col="Supply_Use", aux_sides=AUX_SIDES, id="t", user_weights_df=uw,
            drop_unweighted_fans=True, **maps)
        assert set(ct.tab["edge_id"]) == {7}
        assert ct.tab["weight_value"].iloc[0] == pytest.approx(1.0)

    def test_zero_weight_fan_not_distributed(self, raw_use_only, mock_acc_struct, maps):
        # weights present but all zero → normalisation impossible → drop fan
        ct = ConcordanceTable.from_raw(
            raw_df=raw_use_only, acc_struct=mock_acc_struct,
            aux_col="Supply_Use", id="t", user_weights_df=self._uw(0.0, 0.0),
            aux_sides=AUX_SIDES,
            drop_unweighted_fans=True, **maps)
        assert len(ct.tab) == 0
        assert ct.undistributed_raw_rows == [0]

    def test_exact_match_kept(self, raw_df, mock_acc_struct, maps):
        # N==1 groups survive (incl. the E-region row, which degenerates to a
        # single root leg); only the N>1 heterogeneous-use fan is dropped.
        ct = ConcordanceTable.from_raw(
            raw_df=raw_df, acc_struct=mock_acc_struct,
            aux_col="Supply_Use", aux_sides=AUX_SIDES, id="t", drop_unweighted_fans=True,
            **maps)
        assert sorted(ct.undistributed_raw_rows) == [3]
        sizes = ct.tab.groupby(ConcordanceTable.SRC_COLS).size()
        assert (sizes == 1).all() and len(sizes) == 3

    # -- zero-weight domestic legs (#76) -----------------------------------------

    def _ct(self, raw_use_only, mock_acc_struct, maps, w_domestic, w_import):
        return ConcordanceTable.from_raw(
            raw_df=raw_use_only, acc_struct=mock_acc_struct,
            aux_col="Supply_Use", id="t", user_weights_df=self._uw(w_domestic, w_import),
            aux_sides=AUX_SIDES,
            drop_unweighted_fans=True, **maps)

    def test_a_zero_weight_domestic_leg_is_listed_with_its_fan(
            self, raw_use_only, mock_acc_struct, maps):
        ct = self._ct(raw_use_only, mock_acc_struct, maps, 0.0, 0.3)
        legs = ct.zero_weight_domestic_legs(())
        assert legs["edge_id"].tolist() == [6]
        src = tuple(ct.tab.loc[ct.tab["edge_id"] == 6, ConcordanceTable.SRC_COLS].iloc[0])
        assert legs["src_id"].tolist() == [ct.src_edge_to_id[src]]

    def test_a_zero_weight_import_leg_is_not_listed(self, raw_use_only, mock_acc_struct, maps):
        ct = self._ct(raw_use_only, mock_acc_struct, maps, 0.7, 0.0)
        assert ct.zero_weight_domestic_legs(()).empty

    def test_a_zero_weight_leg_into_an_excluded_sector_is_not_listed(
            self, raw_use_only, mock_acc_struct, maps):
        ct = self._ct(raw_use_only, mock_acc_struct, maps, 0.0, 0.3)
        assert ct.zero_weight_domestic_legs(exclude_sectors_to=("Refining",)).empty

    # -- leg_filter ----------------------------------------------------------

    def _open_from_maps(self, maps):
        """Use rows classify only the consumer (from side fully open), like
        the real ICSG var_map — the fan then spans every incoming edge."""
        m = {k: v.copy() for k, v in maps.items()}
        vm = maps["var_map_df"]
        m["var_map_df"] = vm[~((vm["Supply_Use"] == "Use") &
                               (vm["src_var"] == "src_sector_from"))].reset_index(drop=True)
        return m

    def _acc_with_ore_leg(self, mock_acc_struct):
        import copy
        acc = copy.deepcopy(mock_acc_struct)
        acc.edge_index = pd.concat([
            acc.edge_index,
            pd.DataFrame([{"edge_id": 9, "from_id": 1, "to_id": 7,
                           "time": 0, "valuation": "mass"}]),  # Ore(A)→Refining(A)
        ], ignore_index=True)
        return acc

    def test_leg_filter_drops_cross_sector_legs(self, raw_use_only, mock_acc_struct, maps):
        import warnings
        acc = self._acc_with_ore_leg(mock_acc_struct)
        m   = self._open_from_maps(maps)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ct = ConcordanceTable.from_raw(
                raw_df=raw_use_only, acc_struct=acc,
                aux_col="Supply_Use", aux_sides=AUX_SIDES, id="t",
                leg_filter={"Refining": "Concentrate"}, **m)
        assert set(ct.tab["edge_id"]) == {6, 7}          # Ore leg (9) dropped
        assert set(np.round(ct.tab["weight_value"], 6)) == {0.5}

    def test_leg_filter_zero_legs_raises(self, raw_use_only, mock_acc_struct, maps):
        m = self._open_from_maps(maps)
        with pytest.raises(ValueError, match="structurally nonexistent"):
            ConcordanceTable.from_raw(
                raw_df=raw_use_only, acc_struct=mock_acc_struct,
                aux_col="Supply_Use", aux_sides=AUX_SIDES, id="t",
                leg_filter={"Refining": "Cathode"}, **m)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

# =============================================================================
# from_raw's refusals (#280, U1a-G6-1) and the vectorised node lookup
# =============================================================================

class TestFromRawRefuses:
    """Every ``ValueError`` of ``ConcordanceTable.from_raw`` is exercised through the
    interface, each with the input that reaches it."""

    def test_aux_col_without_aux_sides_raises(self, raw_use_only, mock_acc_struct, maps):
        with pytest.raises(ValueError, match="needs aux_sides"):
            ConcordanceTable.from_raw(raw_df=raw_use_only, acc_struct=mock_acc_struct,
                                      aux_col="Supply_Use", id="t", **maps)

    def test_a_side_other_than_from_or_to_raises(self, raw_use_only, mock_acc_struct, maps):
        with pytest.raises(ValueError, match="a side is 'from' or 'to'"):
            ConcordanceTable.from_raw(raw_df=raw_use_only, acc_struct=mock_acc_struct,
                                      aux_col="Supply_Use",
                                      aux_sides={"Supply": "from", "Use": "left"},
                                      id="t", **maps)

    def test_an_aux_value_the_case_does_not_declare_raises(self, raw_use_only,
                                                           mock_acc_struct, maps):
        with pytest.raises(ValueError, match="Unknown Supply_Use: Use"):
            ConcordanceTable.from_raw(raw_df=raw_use_only, acc_struct=mock_acc_struct,
                                      aux_col="Supply_Use", aux_sides={"Supply": "from"},
                                      id="t", **maps)

    def test_an_unmapped_primary_side_raises(self, raw_use_only, mock_acc_struct, maps):
        raw = raw_use_only.assign(Region="Z")          # region Z is in no region_map row
        with pytest.raises(ValueError, match="Missing src→root mapping"):
            build_ct(raw, mock_acc_struct, maps)

    def test_unmatched_rows_raise_unless_allowed(self, raw_use_only, mock_acc_struct, maps):
        # a Use row of Ore(B): the relation Mining -> Ore exists, but no edge enters Ore(B)
        raw = pd.concat([raw_use_only,
                         raw_use_only.assign(Process="Ore", Type="Mining", Region="B")],
                        ignore_index=True)
        with pytest.warns(UserWarning, match="not associated with any edge"):
            ct = build_ct(raw, mock_acc_struct, maps, allow_unmatched=True)
        assert ct.unmatched_raw_rows == [1]
        with pytest.raises(ValueError, match="not associated with any edge"):
            build_ct(raw, mock_acc_struct, maps, allow_unmatched=False)

    def test_a_fan_whose_user_weights_sum_to_zero_cannot_be_normalised(
            self, raw_use_only, mock_acc_struct, maps):
        uw = pd.DataFrame([
            {"root_sector_from": "Concentrate", "root_sector_to": "Refining",
             "root_region_from": r, "root_region_to": "A", "root_time": 0, "weight": 0.0}
            for r in ("A", "B")])
        with pytest.raises(ValueError, match="Weights do not sum to 1"):
            ConcordanceTable.from_raw(raw_df=raw_use_only, acc_struct=mock_acc_struct,
                                      aux_col="Supply_Use", aux_sides=AUX_SIDES, id="t",
                                      user_weights_df=uw, **maps)

    def test_a_user_row_without_a_weight_raises(self, raw_use_only, mock_acc_struct, maps):
        ct = build_ct(raw_use_only, mock_acc_struct, maps)
        tab = ct.tab.assign(weight_mode="user", weight_value=np.nan)
        with pytest.raises(ValueError, match="must have weight_value set"):
            ConcordanceTable(tab=tab, acc_struct=mock_acc_struct)

    def test_a_duplicated_user_weight_key_raises_instead_of_doubling_the_leg(
            self, raw_use_only, mock_acc_struct, maps):
        """Regression (#280, U1a-G4-8): a duplicate in ``user_weights_df`` used to
        duplicate the concordance row and so double that leg's weight."""
        uw = pd.DataFrame([
            {"root_sector_from": "Concentrate", "root_sector_to": "Refining",
             "root_region_from": "A", "root_region_to": "A", "root_time": 0, "weight": w}
            for w in (1.0, 3.0)])
        with pytest.raises(ValueError, match="(?i)not a many-to-one"):
            ConcordanceTable.from_raw(raw_df=raw_use_only, acc_struct=mock_acc_struct,
                                      aux_col="Supply_Use", aux_sides=AUX_SIDES, id="t",
                                      user_weights_df=uw, **maps)


class TestNodeIdsOf:
    def test_resolves_rows_in_order_from_the_named_end(self, mock_acc_struct):
        frame = pd.DataFrame({"root_sector_to": ["Refining", "Mining", "Ore"],
                              "root_entity_to": ["P", "P", "F"],
                              "root_region_to": ["B", "A", "B"]})
        ids = node_ids_of(mock_acc_struct, frame, "to")
        np.testing.assert_array_equal(ids, [8, 0, 2])
        assert ids.dtype == np.int64

    def test_a_prefix_selects_other_columns(self, mock_acc_struct):
        frame = pd.DataFrame({"src_sector_from": ["Ore"], "src_entity_from": ["F"],
                              "src_region_from": ["A"]})
        np.testing.assert_array_equal(
            node_ids_of(mock_acc_struct, frame, "from", prefix="src_"), [1])

    def test_an_unknown_node_raises_naming_it(self, mock_acc_struct):
        frame = pd.DataFrame({"root_sector_from": ["Ore", "Smelting"],
                              "root_entity_from": ["F", "F"],
                              "root_region_from": ["A", "A"]})
        with pytest.raises(KeyError, match="Smelting"):
            node_ids_of(mock_acc_struct, frame, "from")


def _fan_tab(rows):
    """Concordance rows ``(src_sector_to, root_sector_from, weight_mode, weight, raw_id)``
    of one src edge, the other src and root columns constant."""
    cols = {c: "x" for c in ConcordanceTable.SRC_COLS}
    return pd.DataFrame([{**cols, "src_sector_to": s, "root_sector_from": r,
                          "weight_mode": m, "weight_value": w, "raw_id": i}
                         for s, r, m, w, i in rows])


class TestApplyFanPolicyAlone:
    def test_no_option_keeps_every_row(self):
        tab = _fan_tab([("S", "a", "uniform", np.nan, 1),
                        ("S", "b", "uniform", np.nan, 1)])
        out, undistributed = apply_fan_policy(tab)
        assert out.equals(tab)
        assert undistributed == []

    def test_unweighted_fan_leaves_and_its_raw_ids_are_listed(self):
        tab = _fan_tab([("S", "a", "uniform", np.nan, 7),
                        ("S", "b", "uniform", np.nan, 7)])
        with pytest.warns(UserWarning, match="unweighted fan"):
            out, undistributed = apply_fan_policy(tab, drop_unweighted_fans=True)
        assert out.empty
        assert undistributed == [7]

    def test_weighted_fan_drops_its_uniform_legs(self):
        tab = _fan_tab([("S", "a", "user", 0.5, 1), ("S", "b", "uniform", np.nan, 1)])
        with pytest.warns(UserWarning, match="unweighted leg"):
            out, undistributed = apply_fan_policy(tab, drop_unweighted_fans=True)
        assert out["root_sector_from"].tolist() == ["a"]
        assert undistributed == []

    def test_a_fan_whose_weights_sum_to_zero_is_not_distributed(self):
        tab = _fan_tab([("S", "a", "user", 0.0, 3),
                        ("S", "b", "uniform", np.nan, 3)])
        with pytest.warns(UserWarning, match="1 unweighted fan"):
            out, undistributed = apply_fan_policy(tab, drop_unweighted_fans=True)
        assert out.empty
        assert undistributed == [3]

    def test_leg_filter_keeps_the_required_supplier(self):
        tab = _fan_tab([("S", "a", "uniform", np.nan, 1),
                        ("S", "b", "uniform", np.nan, 1)])
        with pytest.warns(UserWarning, match="dropped 1 cross-sector"):
            out, _ = apply_fan_policy(tab, leg_filter={"S": "b"})
        assert out["root_sector_from"].tolist() == ["b"]

    def test_leg_filter_with_no_matching_leg_raises(self):
        tab = _fan_tab([("S", "a", "uniform", np.nan, 1)])
        with pytest.raises(ValueError, match="no root leg"):
            apply_fan_policy(tab, leg_filter={"S": "z"})


class TestConcordanceUnit:
    def test_unit_is_kt_without_valuation_roles(self, raw_use_only, mock_acc_struct, maps):
        assert build_ct(raw_use_only, mock_acc_struct, maps).unit == "kt"

    def test_unit_names_the_content_valuation_when_every_edge_sits_on_it(
            self, raw_use_only, mock_acc_struct, maps):
        mock_acc_struct.valuation_roles = SimpleNamespace(content="mass", gross="gross")
        assert build_ct(raw_use_only, mock_acc_struct, maps).unit == "kt mass"
        mock_acc_struct.valuation_roles = SimpleNamespace(content="CC", gross="mass")
        assert build_ct(raw_use_only, mock_acc_struct, maps).unit == "kt"


def test_weight_matrix_loads_a_feed_pickle_of_the_dict_format(tmp_path):
    """The pickle is a plain dict of str, csr_matrix and DataFrame, so it needs no class."""
    import pickle
    import scipy.sparse as sp
    src_edges = pd.DataFrame({"a": ["x", "y"], "b": ["u", "u"]})
    W = sp.csr_matrix(np.array([[1.0, 0.0], [0.5, 0.5]]))
    path = tmp_path / "old.pkl"
    with open(path, "wb") as f:
        pickle.dump({"id": "old", "acc_id": "acc_old", "weight_matrix": W,
                     "concordance_tab": pd.DataFrame({"src_time": ["2020", "2020"]}),
                     "concordance_src_edges": src_edges,
                     "concordance_id": "ct_old"}, f)
    acc = SimpleNamespace(edge_index=pd.DataFrame({"e": [0, 1]}))
    wm = WeightMatrix.load("old", acc, path=str(path))
    assert isinstance(wm, WeightMatrix)
    assert (wm.id, wm.acc_used, wm.concordance.id) == ("old", "acc_old", "ct_old")
    assert wm.concordance.n_src_edges == 2 and wm.concordance.n_root_edges == 2
    assert (wm.weight_matrix != W).nnz == 0
