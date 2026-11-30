"""
test_admissibility.py
=====================
The vectorised admissibility table (``pysuto.admissibility``) reproduces the edge set and
the edge order of the per-pair Python predicates it replaced, which are kept here as the
reference. The edge order defines every array index downstream.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from pysuto.acc import AccountingStructure, RuleSet
from pysuto.admissibility import (edge_index_from_pairs, node_pair_table,
                                  structural_masks)
from test_acc_spec import SPEC


def _reference_edges(acc):
    """The per-pair loops this module replaced: node-pair rules, then the region rule, time outer."""
    rs = acc.ruleset
    keys = list(acc.id_to_node.values())

    def node_ok(a, b):
        return rs.is_sector_pair_admissible(a[0], b[0]) and (a[1], b[1]) in rs.accounting

    n_rule = sum(node_ok(a, b) for a in keys for b in keys)
    rows = []
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            if not node_ok(a, b):
                continue
            if rs.requires_same_region(a[0], b[0], a[1], b[1]) and a[2] != b[2]:
                continue
            for t in acc.time_range:
                for v in acc.valuation:
                    rows.append((i, j, t, v))
    return n_rule, rows


def _reference_masks(acc):
    rs, ei, ni = acc.ruleset, acc.edge_index, acc.node_index
    a, b = ni.loc[ei["from_id"].values], ni.loc[ei["to_id"].values]
    sf, st = a["sector"].values, b["sector"].values
    return {
        "supply":       np.array([(s, d) in rs.supply_pairs for s, d in zip(sf, st)]),
        "use":          np.array([(s, d) in rs.use_pairs for s, d in zip(sf, st)]),
        "tradable":     np.array([s in rs.tradable_flows for s in sf]),
        "sb":           b["entity"].values == "SB",
        "cross_region": a["region"].values != b["region"].values,
    }


def _specs():
    yield SPEC
    # Every accounting row cross-region and a second tradable flow: the region rule
    # then depends on the sector pair, not on the entity pair alone.
    other = copy.deepcopy(SPEC)
    other["tradable"] = ["Ore", "Metal"]
    other["regions"] = ["A", "B"]
    for row in other["accounting"]:
        row["same_region"] = False
    yield other


@pytest.fixture(params=[0, 1], ids=["toy", "cross-region"])
def acc(request):
    return AccountingStructure.from_spec(list(_specs())[request.param], "t")


def test_node_pair_table_and_edge_index_match_the_per_pair_predicates(acc):
    n_rule, rows = _reference_edges(acc)
    pairs = node_pair_table(acc.ruleset, acc.node_index)
    ei = edge_index_from_pairs(pairs, acc.time_range, acc.valuation)

    assert pairs.n_rule_pairs == n_rule
    assert len(rows) > 0
    got = list(zip(ei["from_id"], ei["to_id"], ei["time"], ei["valuation"]))
    assert got == rows
    np.testing.assert_array_equal(ei["edge_id"].to_numpy(), np.arange(len(rows)))


def test_edge_index_dtypes(acc):
    ei = acc.edge_index
    assert list(ei.columns) == ["edge_id", "from_id", "to_id", "time", "valuation"]
    for col in ("edge_id", "from_id", "to_id"):
        assert ei[col].dtype == np.int64
    assert ei["time"].dtype == object and ei["valuation"].dtype == object
    assert acc.n_edges == len(ei)


def test_structural_masks_match_the_per_edge_set_lookups(acc):
    got = structural_masks(acc.ruleset, acc.edge_index, acc.node_index)
    ref = _reference_masks(acc)
    assert set(got) == set(ref)
    for name, arr in ref.items():
        assert got[name].dtype == bool
        np.testing.assert_array_equal(got[name], arr, err_msg=name)
    # The structure carries exactly these masks.
    for name, arr in got.items():
        np.testing.assert_array_equal(acc.masks[name], arr)


def test_empty_rule_tables_give_no_edge():
    rs = RuleSet.from_tables(set(), set(), set(), {})
    ni = pd.DataFrame({"sector": ["A", "B"], "entity": ["Flow", "Flow"],
                       "region": ["R", "R"]})
    pairs = node_pair_table(rs, ni)
    assert pairs.n_rule_pairs == 0 and len(pairs.from_id) == 0
    assert len(edge_index_from_pairs(pairs, ["2001"], ["Mass"])) == 0


def _nodes(**over):
    df = pd.DataFrame({"sector": ["A", "B"], "entity": ["Flow", "Flow"],
                       "region": ["R", "R"]})
    for col, val in over.items():
        df.loc[0, col] = val
    return df


@pytest.mark.parametrize("col", ["sector", "entity", "region"])
def test_a_node_with_a_missing_label_raises(col):
    rs = RuleSet.from_tables({("A", "B")}, set(), set(), {("Flow", "Flow"): True})
    with pytest.raises(ValueError, match="missing"):
        node_pair_table(rs, _nodes(**{col: None}))


def test_a_node_index_not_indexed_from_zero_raises():
    rs = RuleSet.from_tables({("A", "B")}, set(), set(), {("Flow", "Flow"): True})
    ni = _nodes()
    ni.index = [1, 2]
    with pytest.raises(ValueError, match="0 … n-1"):
        node_pair_table(rs, ni)
    ei = pd.DataFrame({"from_id": [1], "to_id": [2]})
    with pytest.raises(ValueError, match="0 … n-1"):
        structural_masks(rs, ei, ni)
