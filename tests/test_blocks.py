"""
test_blocks.py
==============
Stage 6 — the block taxonomy and the one pivot-and-reindex that PSUT blocks and
PIOT tables share (``pysuto.blocks``). Tests cross its interface only; the
toy chain is test_psut's.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from test_psut import _full_vector, _legacy_results, _make_toy_acc  # noqa: E402

from pysuto import blocks as B  # noqa: E402


def _nodes():
    rows = [("Smelting", "Process", "B", None, None),
            ("Mining", "Process", "A", None, None),
            ("Mining", "Process", "B", None, None),
            ("Ore", "Flow", "A", None, None),
            ("Nature", "SB", "A", "Nature", "nature"),
            ("Scrap", "SB", "A", "Scrap", "secondary"),
            ("Use", "SB", "B", "FD", "final_demand"),
            ("Use", "SB", "A", "FD", "final_demand")]
    return pd.DataFrame(
        rows, columns=["sector", "entity", "region", "entity_sub", "role"])


def test_one_table_names_every_block_by_its_row_and_column_axis():
    assert B.BLOCKS == ("S", "U", "Y", "E", "O", "P", "W")
    assert B.BLOCK_AXES["S"] == (B.PROCESS, B.FLOW)
    assert B.BLOCK_AXES["Y"] == (B.FLOW, B.FINAL_DEMAND)
    assert B.BLOCK_AXES["E"][0] == B.NATURE and B.BLOCK_AXES["P"][1] == B.SECONDARY
    axes = (B.PROCESS, B.FLOW, B.NATURE, B.SECONDARY, B.FINAL_DEMAND)
    assert [a.name for a in axes] == [
        "process", "flow", "nature", "secondary", "final_demand"]


def test_classify_blocks_reads_the_same_table_as_the_labels():
    """An edge between the nodes of two axes lands in the block that names them."""
    roles = {"Nature": "nature", "Scrap": "secondary", "Use": "final_demand"}
    ends = {B.PROCESS: ("Process", "Mining"), B.FLOW: ("Flow", "Ore"),
            B.NATURE: ("SB", "Nature"), B.SECONDARY: ("SB", "Scrap"),
            B.FINAL_DEMAND: ("SB", "Use")}
    for block, (r, c) in B.BLOCK_AXES.items():
        meta = pd.DataFrame({"from_entity": [ends[r][0]], "from_sector": [ends[r][1]],
                             "to_entity": [ends[c][0]], "to_sector": [ends[c][1]]})
        assert B.classify_blocks(meta, roles).tolist() == [block]


def test_axis_labels_are_the_sorted_nodes_of_the_axis():
    n = _nodes()
    procs = B.axis_labels(n, B.PROCESS)
    assert procs.tolist() == [("A", "Mining"), ("B", "Mining"), ("B", "Smelting")]
    assert list(procs.names) == ["region", "process"]
    assert B.axis_labels(n, B.FINAL_DEMAND).tolist() == [("A", "Use"), ("B", "Use")]
    assert list(B.axis_labels(n, B.NATURE).names) == ["region", "nature"]
    assert B.axis_labels(n, B.SECONDARY).tolist() == [("A", "Scrap")]


def test_axis_labels_of_an_absent_axis_are_empty_with_their_names():
    n = _nodes()[lambda d: d["entity"] != "Flow"]
    flows = B.axis_labels(n, B.FLOW)
    assert len(flows) == 0 and list(flows.names) == ["region", "flow"]


def _rows():
    return pd.DataFrame({
        "from_region": ["A", "A", "A", "B"], "from_sector": ["Mining"] * 3 + ["Smelting"],
        "to_region":   ["B", "B", "A", "B"],
        "to_sector":   ["Smelting"] * 2 + ["Mining", "Mining"],
        "val": [1.0, 2.0, 4.0, 8.0]})


def test_pivot_sums_reindexes_and_names_the_levels():
    n = _nodes()
    procs = B.axis_labels(n, B.PROCESS)
    m = B.pivot(_rows(), procs, procs)
    assert m.index.equals(procs) and m.columns.equals(procs)
    assert list(m.index.names) == list(m.columns.names) == ["region", "process"]
    assert m.loc[("A", "Mining"), ("B", "Smelting")] == 3.0          # duplicate edges sum
    assert m.loc[("B", "Smelting"), ("B", "Mining")] == 8.0
    assert m.to_numpy().sum() == 15.0
    assert (m.dtypes == np.float64).all()


def test_pivot_drops_rows_outside_the_labels_and_fills_the_rest_with_zero():
    n = _nodes()
    procs = B.axis_labels(n, B.PROCESS)
    fds = B.axis_labels(n, B.FINAL_DEMAND)
    m = B.pivot(_rows(), procs, fds)               # no row ends in a final demand
    assert m.shape == (3, 2) and (m.to_numpy() == 0.0).all()
    assert list(m.columns.names) == ["region", "final_demand"]


def test_pivot_of_no_rows_is_a_zero_frame_on_the_labels():
    n = _nodes()
    procs, fds = B.axis_labels(n, B.PROCESS), B.axis_labels(n, B.FINAL_DEMAND)
    m = B.pivot(_rows().iloc[:0], procs, fds)
    assert m.index.equals(procs) and m.columns.equals(fds)
    assert (m.to_numpy() == 0.0).all() and (m.dtypes == np.float64).all()


def test_pivot_reads_other_key_and_value_columns():
    n = _nodes()
    procs = B.axis_labels(n, B.PROCESS)
    rows = pd.DataFrame({"region": ["A", "B"], "process": ["Mining", "Smelting"],
                         "commodity_region": ["A", "A"], "commodity": ["Ore", "Ore"],
                         "share": [0.25, 0.75]})
    flows = B.axis_labels(n, B.FLOW)
    m = B.pivot(rows, procs, flows, index=("region", "process"),
                columns=("commodity_region", "commodity"), values="share")
    assert m.loc[("A", "Mining"), ("A", "Ore")] == 0.25
    assert m.loc[("B", "Smelting"), ("A", "Ore")] == 0.75
    assert m[("A", "Ore")].sum() == 1.0


def test_psut_blocks_and_piot_tables_are_the_pivots_of_the_taxonomy():
    from pysuto.psut import PSUT
    acc = _make_toy_acc()
    psut = PSUT.from_results(_legacy_results(acc, _full_vector(acc)), acc)
    piot = psut.to_piot(level="L")
    for name, (r, c) in B.BLOCK_AXES.items():
        m = psut.block(name, "2020")
        assert m.index.equals(B.axis_labels(psut.nodes, r))
        assert m.columns.equals(B.axis_labels(psut.nodes, c))
    assert piot.Z("2020").index.equals(B.axis_labels(psut.nodes, B.PROCESS))
    assert piot.D("2020").columns.equals(B.axis_labels(psut.nodes, B.FLOW))
    fd = B.axis_labels(psut.nodes, B.FINAL_DEMAND)
    assert piot.y("2020", by="fd").columns.equals(fd)
