"""Tests of the case-parametrised Stage 2 algorithms in ``pysuto.impute`` (#144) on a toy
accounting structure that shares no label with copper: valuations ``Gr``/``Ct``, sectors
``Widget``/``Gadget``/``Mill``/``Shop``/``Zed``."""
import numpy as np
import pandas as pd

from pysuto.acc import ValuationRoles
from pysuto.impute import (
    ScreenContext,
    damp_leg_sigma,
    screen_contradicted_nodes,
    screen_outlier_trade_legs,
    time_interp_scope,
)

# nodes: (sector, entity, region)
_NODES = [
    ("Widget", "Flow",    "North"),   # 0 exporter flow
    ("Widget", "Flow",    "South"),   # 1 exporter flow
    ("Gadget", "Flow",    "North"),   # 2 exporter flow
    ("Shop",   "Process", "East"),    # 3 importer
    ("Mill",   "Process", "North"),   # 4 producer
    ("Mill",   "Process", "South"),   # 5 producer
]
# (from, to), each in Gr + Ct
_EDGES = [(4, 0), (5, 1), (0, 3), (1, 3), (2, 3)]


class _Acc:
    def __init__(self):
        self.node_index = pd.DataFrame(_NODES, columns=["sector", "entity", "region"])
        self.valuation_roles = ValuationRoles(content="Ct", gross="Gr")
        rows, eid = [], 0
        for f, t in _EDGES:
            for val in ("Gr", "Ct"):
                rows.append((eid, f, t, "2020", val))
                eid += 1
        self.edge_index = pd.DataFrame(
            rows, columns=["edge_id", "from_id", "to_id", "time", "valuation"])
        self.n_edges = len(rows)


class _Agg:
    def __init__(self, n):
        self.f_agg = np.zeros(n)
        self.sigma_agg = np.full(n, 1.0)
        self.coverage = np.zeros(n, dtype=bool)


class _Log:
    def warning(self, *a, **k): pass
    def info(self, *a, **k): pass


def _set(agg, eid, f):
    agg.f_agg[eid] = f
    agg.coverage[eid] = True


def test_time_interp_scope_takes_the_stock_labels_as_given():
    ei = pd.DataFrame({"region_from": ["A", "A", "A"],
                       "region_to":   ["A", "B", "A"],
                       "sector_to":   ["Use", "Use", "Tank"]})
    scope = time_interp_scope(ei, True, ("Tank", "Vault"), _Log())
    np.testing.assert_array_equal(scope, [True, False, False])
    scope = time_interp_scope(ei, False, ("Tank",), _Log())
    np.testing.assert_array_equal(scope, [True, True, False])
    assert time_interp_scope(ei, False, (), _Log()) is None


def test_damping_pins_a_ref_by_the_cases_sector_label():
    acc, agg = _Acc(), _Agg(10)
    for eid, f in ((4, 100.0), (6, 400.0)):          # Widget bilateral Gr legs
        _set(agg, eid, f)
        agg.sigma_agg[eid] = 0.2 * f
    _set(agg, 8, 50.0)                                # Gadget, its own median
    agg.sigma_agg[8] = 0.2 * 50.0
    damp_leg_sigma(ScreenContext.build(acc, agg), 0.5, 1.0, _Log(),
                   a_ref_override={"Widget": 100.0})
    # a_ref pinned at 100: cv = 0.2·(100/400)^0.5 = 0.1 on the 400 leg
    assert np.isclose(agg.sigma_agg[6] / 400.0, 0.1)
    assert np.isclose(agg.sigma_agg[4], 0.2 * 100.0)
    assert np.isclose(agg.sigma_agg[8], 0.2 * 50.0)
    assert agg.sigma_agg[5] == 1.0                    # Ct twin untouched


def test_outlier_screen_reads_labels_and_roles_from_args(tmp_path):
    acc, agg = _Acc(), _Agg(10)
    csv = tmp_path / "params.csv"
    pd.DataFrame([{"param_id": "concwidget", "param_type": "concentration",
                   "a_sector_from": "Widget", "a_valuation": "Gr",
                   "value_nominal": 0.5}]).to_csv(csv, index=False)
    _set(agg, 1, 100.0)          # North production, Ct
    _set(agg, 3, 100.0)          # South production, Ct
    _set(agg, 4, 1000.0)         # North exports 500 Ct = 5x -> flagged
    _set(agg, 6, 150.0)          # South exports 75 Ct = 0.75x -> kept
    report = screen_outlier_trade_legs(ScreenContext.build(acc, agg), str(csv), _Log(),
                                       k=3.0, cv=2.0)
    assert list(report["region_from"]) == ["North"]
    assert np.isclose(agg.sigma_agg[4], 2.0 * 1000.0)
    assert agg.sigma_agg[6] == 1.0


def test_contradicted_node_screen_judges_the_given_sector():
    acc = _Acc()
    acc.node_index = pd.DataFrame({"sector": ["Mill", "Zed", "Shop"],
                                   "entity": ["Process", "Flow", "Process"],
                                   "region": ["A", "A", "A"]})
    acc.edge_index = pd.DataFrame(
        {"edge_id": [0, 1], "from_id": [0, 1], "to_id": [1, 2],
         "time": ["2020", "2020"], "valuation": ["Ct", "Ct"]})
    agg = _Agg(2)
    agg.f_agg[:] = [100.0, 20.0]
    agg.coverage[:] = True
    report = screen_contradicted_nodes(ScreenContext.build(acc, agg), _Log(),
                                       sectors=("Zed",), cv=1.0)
    assert list(report["sector"]) == ["Zed"]
    assert np.isclose(agg.sigma_agg[1], 20.0) and agg.sigma_agg[0] == 1.0


def test_the_context_expands_the_edge_index_once_for_both_pre_impute_screens(
        tmp_path, monkeypatch):
    import pysuto.impute.screens as screens
    calls = []
    real = screens.expand_edge_index
    monkeypatch.setattr(screens, "expand_edge_index",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    csv = tmp_path / "params.csv"
    pd.DataFrame([{"param_id": "concwidget", "param_type": "concentration",
                   "a_sector_from": "Widget", "a_valuation": "Gr",
                   "value_nominal": 0.5}]).to_csv(csv, index=False)
    sc = ScreenContext.build(_Acc(), _Agg(10))
    damp_leg_sigma(sc, 0.5, 1.0, _Log())
    screen_outlier_trade_legs(sc, str(csv), _Log(), k=3.0, cv=2.0)
    assert len(calls) == 1


def test_set_sigma_is_the_screens_only_write_to_sigma_agg():
    acc, agg = _Acc(), _Agg(10)
    sc = ScreenContext.build(acc, agg)
    np.testing.assert_array_equal(sc.f, agg.f_agg)
    sc.set_sigma(np.array([4, 6]), np.array([0.5, 0.7]))
    assert agg.sigma_agg[4] == 0.5 and agg.sigma_agg[6] == 0.7
    assert (np.delete(agg.sigma_agg, [4, 6]) == 1.0).all()


def _nan_prior(n, covered):
    """A prior whose uncovered edges are NaN, as the aggregation leaves them."""
    agg = _Agg(n)
    agg.f_agg[:] = np.nan
    for eid, f, sigma in covered:
        agg.f_agg[eid], agg.coverage[eid], agg.sigma_agg[eid] = f, True, sigma
    return agg


def test_the_screens_write_the_sigma_of_the_pre_context_code_on_a_nan_prior(tmp_path):
    """The values are pinned from the screens before ScreenContext (46d75cb): NaN f_agg on
    uncovered edges reads as 0 and selects no leg."""
    csv = tmp_path / "params.csv"
    pd.DataFrame([{"param_id": "concwidget", "param_type": "concentration",
                   "a_sector_from": "Widget", "a_valuation": "Gr",
                   "value_nominal": 0.5}]).to_csv(csv, index=False)
    acc = _Acc()
    agg = _nan_prior(10, [(1, 100.0, 1.0), (3, 100.0, 1.0), (4, 1000.0, 300.0),
                          (6, 150.0, 45.0), (8, 50.0, 10.0)])
    sc = ScreenContext.build(acc, agg)
    damp_leg_sigma(sc, 0.5, 1.0, _Log())
    np.testing.assert_allclose(
        agg.sigma_agg, [1, 1, 1, 1, 227.4862633215465, 1, 88.10505093353046, 1,
                        10.000000000000002, 1], rtol=1e-12)
    screen_outlier_trade_legs(sc, str(csv), _Log(), k=3.0, cv=2.0)
    np.testing.assert_allclose(
        agg.sigma_agg, [1, 1, 1, 1, 2000.0, 1, 88.10505093353046, 1,
                        10.000000000000002, 1], rtol=1e-12)

    agg = _nan_prior(10, [])                     # content edges complete, Mass NaN
    agg.f_agg[1::2] = 0.0
    agg.f_agg[1], agg.f_agg[3], agg.f_agg[5] = 100.0, 100.0, 20.0
    agg.coverage[[1, 3, 5]] = True
    screen_contradicted_nodes(ScreenContext.build(acc, agg), _Log(),
                              sectors=("Widget",), cv=1.0)
    np.testing.assert_allclose(agg.sigma_agg, [1, 1, 1, 1, 1, 20.0, 1, 1, 1, 1],
                               rtol=1e-12)
