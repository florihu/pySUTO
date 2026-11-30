"""test_uncprop_diag_command.py
============================
``python -m pysuto uncprop-diag`` renders a run under another data directory. Split from
``tests/test_uncprop_diag.py`` (#304); the persisted chain comes from there.
"""
from __future__ import annotations

from test_uncprop_diag import CSVS, STEMS, _persisted_chain


def test_the_diag_command_renders_a_run_under_another_data_dir(tmp_path, monkeypatch):
    from pysuto.__main__ import main
    monkeypatch.setattr("pysuto.commands.start_run_log", lambda *a: None)
    data = tmp_path / "other_data"
    rid, dirs, _ = _persisted_chain(data / "proc", tmp_path, monkeypatch)
    assert main(["uncprop-diag", rid, "--data-dir", str(data)]) == 0
    out = data / "proc" / "uncprop" / rid / "diag"
    assert sorted(p.name for p in out.glob("*.csv")) == sorted(CSVS)
    assert len(list(out.glob("*.png"))) == len(STEMS)
