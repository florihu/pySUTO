"""test_tidyview.py
=================
The base of PSUT and PIOT: one provenance value, period/valuation resolution,
the repr and the Sankey delegate (issue #257).
"""
from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from pysuto.tidyview import Provenance, TidyView


def _view(provenance=None, **kw):
    table = pd.DataFrame({"period": ["2019", "2020", "2020"],
                          "valuation": ["Mass", "Mass", "CC"],
                          "block": ["S", "S", "U"], "val": [1.0, 2.0, 3.0]},
                         index=[5, 6, 7])
    nodes = pd.DataFrame({"sector": ["A"], "entity": ["Process"], "region": ["R"]},
                         index=[9])
    return TidyView(table, nodes, valuations=["Mass", "CC"], primary="CC",
                    provenance=provenance, **kw)


def test_provenance_defaults_and_is_immutable():
    p = Provenance()
    assert (p.acc_id, p.acc_ref, p.opt_run_id, p.const_run_id, p.aggregation) == \
        ("", {}, None, None, ())
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.acc_id = "x"


def test_provenance_copies_acc_ref_and_steps_append():
    ref = {"id": "toy", "version": 1}
    p = Provenance(acc_id="toy", acc_ref=ref)
    ref["version"] = 2
    assert p.acc_ref == {"id": "toy", "version": 1}           # copied at construction
    q = p.with_step({"region": "World"}).with_step({"region": None})
    assert p.aggregation == ()
    assert q.aggregation == ({"region": "World"}, {"region": None})
    assert q.acc_id == "toy" and q.acc_ref == p.acc_ref


def test_view_forwards_provenance_and_resets_index():
    p = Provenance(acc_id="toy", acc_ref={"id": "toy"}, opt_run_id="o", const_run_id="c")
    v = _view(p)
    assert v.provenance is p
    assert (v.acc_id, v.acc_ref, v.opt_run_id, v.const_run_id) == \
        ("toy", {"id": "toy"}, "o", "c")
    assert v.aggregation == [] and isinstance(v.aggregation, list)
    assert list(v.table.index) == [0, 1, 2] and list(v.nodes.index) == [0]
    assert _view().provenance == Provenance()


def test_primary_must_be_a_valuation():
    with pytest.raises(ValueError, match="primary"):
        TidyView(pd.DataFrame(), pd.DataFrame(), valuations=["Mass"], primary="CC")


def test_periods_and_resolve():
    v = _view()
    assert v.periods() == ["2019", "2020"] and v.latest() == "2020"
    assert v.resolve() == ("2020", "CC")
    assert v.resolve(2019, "Mass") == ("2019", "Mass")
    with pytest.raises(KeyError, match="TidyView"):
        v.resolve("1999")
    with pytest.raises(KeyError, match="valuation"):
        v.resolve(valuation="Nope")


def test_unit_of_and_repr():
    v = _view(valuation_units={"CC": "kt CC"})
    assert v.unit_of("CC") == "kt CC" and v.unit_of("Mass") == "kt"
    assert repr(_view(Provenance(acc_id="toy"))) == (
        "TidyView(acc='toy', valuations=['Mass', 'CC'], primary='CC', "
        "periods=2019..2020 (2), rows=3, blocks[CC]={'U': 1})")


def test_derive_swaps_table_keeps_the_rest():
    v = _view(Provenance(acc_id="toy"))
    step = Provenance(acc_id="toy", aggregation=({"region": "World"},))
    w = v._derive(v.table.iloc[:1], provenance=step)
    assert len(w.table) == 1 and list(w.table.index) == [0]
    assert w.provenance is step and w.nodes is v.nodes
    assert len(v.table) == 3 and v.provenance.aggregation == ()
    assert _view(Provenance(acc_id="toy"))._derive(v.table).provenance.acc_id == "toy"
