"""test_psut_step.py
=================
``python -m pysuto psut`` (``Step("psut").run``): one parquet per period, the provenance
and the Sankey HTML. Split from ``tests/test_psut.py`` (#304); the fixtures come from
there.
"""
from __future__ import annotations

import pytest

from pysuto.steps import step
from pysuto.tutorial import toy
from test_psut import (  # noqa: F401
    F, PERIODS, _persist_opt_chain, patched_acc_load, toy_acc)


def test_step_writes_one_parquet_per_period(tmp_path, monkeypatch, toy_acc, F, patched_acc_load):
    from pysuto.registry import PsutRunRegistry
    opt_id, _, _ = _persist_opt_chain(tmp_path, toy_acc, F)
    monkeypatch.chdir(tmp_path)                       # logs/ lands in the tmp dir

    run_id = step("psut").run(toy.CASE, opt_id, "cli", data_dir=str(tmp_path), primary="CC")

    run_dir = tmp_path / "proc" / "psut" / run_id
    for t in PERIODS:
        assert (run_dir / "timesteps" / f"t_{t}.parquet").exists()
    sidecar = PsutRunRegistry(str(tmp_path / "proc" / "psut")).load_sidecar(run_id)
    assert sidecar["parents"]["upstream"] == {"opt_run_id": opt_id, "const_run_id": "const_toy"}
    assert sidecar["parents"]["inputs"]["acc"]["id"] == "toy"
    assert sidecar["label"] == "cli"
    assert sidecar["stage_config"]["primary"] == "CC"


def test_step_records_the_acc_version_the_const_run_names(tmp_path, monkeypatch, toy_acc,
                                                          F, patched_acc_load):
    """#53 item 4: the psut sidecar carries the const run's full acc ref, not the id."""
    from pysuto.registry import PsutRunRegistry
    opt_id, _, _ = _persist_opt_chain(tmp_path, toy_acc, F)
    monkeypatch.chdir(tmp_path)

    run_id = step("psut").run(toy.CASE, opt_id, "", data_dir=str(tmp_path))
    sidecar = PsutRunRegistry(str(tmp_path / "proc" / "psut")).load_sidecar(run_id)
    assert sidecar["parents"]["inputs"]["acc"] == {"id": "toy", "version": 1}


def test_step_writes_sankey_html(tmp_path, monkeypatch, toy_acc, F, patched_acc_load):
    pytest.importorskip("plotly")
    opt_id, _, _ = _persist_opt_chain(tmp_path, toy_acc, F)
    monkeypatch.chdir(tmp_path)

    figs = tmp_path / "figs"
    run = lambda **kw: step("psut").run(toy.CASE, opt_id, "", data_dir=str(tmp_path),
                                        figs_dir=str(figs), png=False, **kw)
    run(sankey=["2020", "2021"])
    for t in PERIODS:
        for name in ("supply_use", "process_network"):
            html = figs / f"sankey_{name}_World_{t}_CC.html"
            assert html.exists() and "sankey" in html.read_text()[:200000]
            assert " kt CC" in html.read_text()          # the content valuation's unit (#286)
    assert not list(figs.glob("*.png"))                                 # png=False
    run(sankey=[])                                   # flag alone → latest
    assert (figs / "sankey_supply_use_World_2021_CC.html").exists()
