"""
test_edge_catalog.py
====================
Unit tests for pysuto.relation.edge_catalog — the typed edge catalog (EdgeKey, the
series grouping, the cache owned by the acc object). The ``_reference_*`` functions are
plain per-edge Python loops (the series dict and feed scope of TimeImputer, the
(region, valuation) groupby of ShareImputer, the agg buckets of ratio_relation) that
the catalog's output is pinned against.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pysuto.relation.edge_catalog import EdgeKey, edge_catalog
from pysuto.relation.param_relation import expand_edge_index
from pysuto.relation.params import A_FIELDS


class _Acc:
    """Shuffled random edge index over 6 nodes, 3 valuations and 6 time labels."""

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.node_index = pd.DataFrame({
            "sector": ["Mine", "Ore", "Mine", "Ore", "Smelt", "Smelt"],
            "entity": ["Process", "Flow", "Process", "Flow", "Process", "Process"],
            "region": ["A", "A", "B", "B", "A", "B"],
        })
        times = ["1995", "2000", "2001", "2003", "2010", "2020"]
        rows = [(f, t, tm, v) for f in range(6) for t in range(6) if f != t
                for tm in times for v in ("Mass", "CC", "Value")]
        rows = [rows[i] for i in rng.permutation(len(rows))[: len(rows) * 2 // 3]]
        self.edge_index = pd.DataFrame(
            rows, columns=["from_id", "to_id", "time", "valuation"])
        self.edge_index.insert(0, "edge_id", np.arange(len(rows)))
        self.n_edges = len(rows)


@pytest.fixture
def acc():
    return _Acc()


# ---- reference loops: the plain per-edge groupings the catalog must equal -----------

def _time_sort_key(t):
    try:
        return (0, int(t))
    except (ValueError, TypeError):
        return (1, str(t))


def _reference_series(ei, scope_mask=None, scope_vals=None):
    all_times = sorted(set(ei["time"].tolist()), key=_time_sort_key)
    t_to_idx = {t: i for i, t in enumerate(all_times)}
    fid = ei["from_id"].to_numpy(dtype=np.int64)
    tid = ei["to_id"].to_numpy(dtype=np.int64)
    val, tim = ei["valuation"].to_numpy(dtype=str), ei["time"].values
    eid = ei["edge_id"].to_numpy(dtype=np.int64)
    series: dict = {}
    for i in range(len(fid)):
        e = int(eid[i])
        if scope_mask is not None and not scope_mask[e]:
            continue
        if scope_vals is not None and val[i] not in scope_vals:
            continue
        series.setdefault((fid[i], tid[i], val[i]), {})[t_to_idx[tim[i]]] = e
    return [(k, [(t, m[t]) for t in sorted(m)]) for k, m in series.items()]


def _reference_feed_scope(ei, feed_obs):
    fid = ei["from_id"].to_numpy(dtype=np.int64)
    tid = ei["to_id"].to_numpy(dtype=np.int64)
    val, eid = ei["valuation"].to_numpy(dtype=str), ei["edge_id"].to_numpy(dtype=np.int64)
    seen: dict = {}
    for i in range(len(fid)):
        key = (fid[i], tid[i], val[i])
        if feed_obs[int(eid[i])]:
            seen[key] = True
        else:
            seen.setdefault(key, False)
    mask = np.zeros(int(eid.max()) + 1, dtype=bool)
    for i in range(len(fid)):
        if seen.get((fid[i], tid[i], val[i]), False):
            mask[int(eid[i])] = True
    return mask


def _reference_share_groups(net, base_parts):
    out = []
    for (region, val), grp in net.groupby(["region_to", "valuation"]):
        net_ser = {str(t): int(e) for t, e in zip(grp["time"], grp["edge_id"])}
        base_ser: dict = {}
        for b in base_parts:
            b = b[(b["region_to"] == region) & (b["valuation"] == val)]
            for t, e in zip(b["time"], b["edge_id"]):
                base_ser.setdefault(str(t), []).append(int(e))
        out.append(((region, val), net_ser, base_ser))
    return out


def _reference_buckets(ei, a_edges, b_edges):
    r_all, t_all, v_all = (ei[c].astype(str).to_numpy()
                           for c in ("region_to", "time", "valuation"))
    ra, ta, va = r_all[a_edges], t_all[a_edges], v_all[a_edges]
    rb, tb, vb = r_all[b_edges], t_all[b_edges], v_all[b_edges]
    out = []
    for r, t, v in sorted(set(zip(ra, ta, va)) & set(zip(rb, tb, vb))):
        out.append(((r, t, v), a_edges[(ra == r) & (ta == t) & (va == v)].tolist(),
                    b_edges[(rb == r) & (tb == t) & (vb == v)].tolist()))
    return out


# ---- the catalog's own surface ---------------------------------------------------------

def test_edge_key_fields_follow_the_param_selector_columns():
    assert EdgeKey._fields == tuple(ec for _, ec, _ in A_FIELDS)


def test_frame_is_the_expanded_edge_index(acc):
    cat = edge_catalog(acc)
    exp = expand_edge_index(acc.edge_index, acc.node_index)
    pd.testing.assert_frame_equal(cat.frame, exp)
    np.testing.assert_array_equal(cat.edge_ids, exp["edge_id"].to_numpy(dtype=np.int64))
    assert cat.edge_ids.dtype == np.int64


def test_key_of_and_edge_id_round_trip(acc):
    cat = edge_catalog(acc)
    for eid in (0, 5, acc.n_edges - 1):
        key = cat.key_of(eid)
        assert isinstance(key, EdgeKey)
        assert cat.edge_id(key) == eid
        assert cat.edge_id(tuple(key)) == eid
        row = cat.frame.iloc[eid]
        assert (key.sector_from, key.region_to, key.time, key.valuation) == (
            row["sector_from"], row["region_to"], row["time"], row["valuation"])
    assert cat.edge_id(EdgeKey(*(["nope"] * 8))) is None


def test_field_values_and_masks(acc):
    cat = edge_catalog(acc)
    assert cat.field_values("valuation") == ["CC", "Mass", "Value"]
    m = cat.value_mask("region_to", "B")
    np.testing.assert_array_equal(m, cat.frame["region_to"].to_numpy(dtype=str) == "B")
    assert cat.value_mask("region_to", "Z") is None
    same = cat.same_mask("region_from", "region_to")
    frame = cat.frame
    np.testing.assert_array_equal(
        same,
        frame["region_from"].to_numpy(dtype=str) == frame["region_to"].to_numpy(dtype=str))


def test_times_are_sorted_numerically_then_by_text():
    acc = _Acc()
    acc.edge_index["time"] = acc.edge_index["time"].replace(
        {"2020": "n/a", "1995": "999"})
    cat = edge_catalog(acc)
    assert cat.times == ["999", "2000", "2001", "2003", "2010", "n/a"]


# ---- the cache is owned by the acc object ----------------------------------------------

def test_catalog_is_built_once_per_acc(acc):
    assert edge_catalog(acc) is edge_catalog(acc)


def test_catalog_is_rebuilt_when_the_edge_index_is_replaced(acc):
    first = edge_catalog(acc)
    acc.edge_index = acc.edge_index.iloc[:10].reset_index(drop=True)
    second = edge_catalog(acc)
    assert second is not first and len(second.frame) == 10


def test_a_new_acc_never_inherits_the_catalog_of_a_dead_one():
    a = _Acc(1)
    n = len(edge_catalog(a).frame)
    del a
    b = _Acc(2)
    b.edge_index = b.edge_index.iloc[:7].reset_index(drop=True)
    assert len(edge_catalog(b).frame) == 7 != n


# ---- series pinned against the reference loops --------------------------------------

def _as_pairs(series, cat):
    return [(s.key, list(zip(s.ranks.tolist(), s.edge_ids.tolist()))) for s in series]


@pytest.mark.parametrize("seed", [0, 3])
def test_series_equal_the_reference_series_loop(seed):
    acc = _Acc(seed)
    cat = edge_catalog(acc)
    ref = _reference_series(acc.edge_index)
    got = _as_pairs(cat.series(cat.edge_ids), cat)
    assert [k for k, _ in ref] == [tuple(k) for k, _ in got]
    assert [p for _, p in ref] == [p for _, p in got]


def test_series_of_a_filtered_edge_set_numbers_series_by_first_kept_edge(acc):
    cat = edge_catalog(acc)
    rng = np.random.default_rng(7)
    mask = rng.random(acc.n_edges) < 0.4
    vals = {"Mass", "CC"}
    keep = mask[cat.edge_ids] & np.isin(
        cat.frame["valuation"].to_numpy(dtype=str), list(vals))
    ref = _reference_series(acc.edge_index, scope_mask=mask, scope_vals=vals)
    got = _as_pairs(cat.series(cat.edge_ids[keep]), cat)
    assert [k for k, _ in ref] == [tuple(k) for k, _ in got]
    assert [p for _, p in ref] == [p for _, p in got]


def test_series_any_matches_the_feed_scope_loop(acc):
    cat = edge_catalog(acc)
    flag = np.random.default_rng(5).random(acc.n_edges) < 0.1
    np.testing.assert_array_equal(
        cat.series_any(flag), _reference_feed_scope(acc.edge_index, flag))


def test_series_equal_the_reference_region_valuation_groupby(acc):
    cat = edge_catalog(acc)
    ei = cat.frame
    net = ei[(ei["sector_to"] == "Smelt")]
    parts = [ei[(ei["sector_from"] == "Mine")], ei[(ei["sector_from"] == "Ore")]]
    ref = _reference_share_groups(net, parts)
    base_ids = np.concatenate([p["edge_id"].to_numpy(dtype=np.int64) for p in parts])
    nets = cat.series(net["edge_id"].to_numpy(dtype=np.int64),
                      by=("region_to", "valuation"), sort_keys=True)
    bases = {s.key: s for s in cat.series(base_ids, by=("region_to", "valuation"))}
    assert [k for k, _, _ in ref] == [s.key for s in nets]
    for (key, net_ser, base_ser), s in zip(ref, nets):
        assert {t: ids[-1] for t, ids in s.by_time().items()} == net_ser
        got = bases[key].by_time() if key in bases else {}
        assert got == base_ser
        assert list(s.by_time()) == sorted(net_ser, key=int)


def test_group_matches_the_agg_bucket_loop(acc):
    cat = edge_catalog(acc)
    rng = np.random.default_rng(11)
    a = np.sort(rng.choice(acc.n_edges, 60, replace=False)).astype(np.int64)
    b = np.sort(rng.choice(acc.n_edges, 80, replace=False)).astype(np.int64)
    by = ("region_to", "time", "valuation")
    ga, gb = cat.group(a, by), cat.group(b, by)
    got = [(k, ga[k].tolist(), gb[k].tolist()) for k in sorted(set(ga) & set(gb))]
    assert got == _reference_buckets(cat.frame, a, b)
    assert list(ga) == sorted(ga)


def test_empty_edge_set_gives_no_series(acc):
    cat = edge_catalog(acc)
    empty = np.array([], dtype=np.int64)
    assert cat.series(empty) == []
    assert cat.group(empty, ("region_to",)) == {}


def test_duplicate_edges_raise_naming_them():
    acc = _Acc()
    acc.edge_index = pd.concat([acc.edge_index, acc.edge_index.iloc[[3]]],
                               ignore_index=True)
    acc.edge_index["edge_id"] = np.arange(len(acc.edge_index))
    with pytest.raises(ValueError, match="repeat a"):
        edge_catalog(acc)


def test_same_mask_is_built_once_per_pair(acc):
    cat = edge_catalog(acc)
    first = cat.same_mask("region_from", "region_to")
    assert first is cat.same_mask("region_from", "region_to")


def test_a_series_key_is_read_by_column_name(acc):
    cat = edge_catalog(acc)
    s = cat.series(cat.edge_ids, by=("region_to", "valuation"))[0]
    assert s.value("valuation") == s.key[1] and s.value("region_to") == s.key[0]
