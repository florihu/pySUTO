"""test_acc_command.py
===================
``python -m pysuto acc`` picks the reader from what ``current/`` holds: the acc.json route
builds what the ods route builds, and a folder holding both is refused. Split from
``tests/test_acc_spec.py`` (#304), whose spec readers need no application; the fixtures
come from there.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pysuto.__main__ import main
from test_acc_spec import _write_json_case, _write_ods_case


def _run_acc(monkeypatch, tmp_path: Path, data_dir: Path) -> None:
    monkeypatch.setattr("pysuto.commands.start_run_log", lambda *a: None)
    main(["acc", "--id", "toy", "--data-dir", str(data_dir)])


def test_acc_command_builds_from_acc_json_what_it_builds_from_the_ods_files(tmp_path,
                                                                          monkeypatch):
    _write_ods_case(tmp_path / "ods" / "input" / "acc" / "toy" / "current")
    _write_json_case(tmp_path / "json" / "input" / "acc" / "toy" / "current")
    _run_acc(monkeypatch, tmp_path, tmp_path / "ods")
    _run_acc(monkeypatch, tmp_path, tmp_path / "json")
    for name in ("edge_index.csv", "metadata.json", "node_index.csv",
                 "root_nodes.csv", "bounds_l.npy", "bounds_u.npy", "masks_user.npz"):
        assert ((tmp_path / "json" / "proc" / "acc" / "toy" / name).read_bytes()
                == (tmp_path / "ods" / "proc" / "acc" / "toy" / name).read_bytes()), name


@pytest.mark.parametrize("ods_file", ["root.ods", "rules.ods", "bounds.ods", "masks.csv"])
def test_acc_command_refuses_a_current_dir_holding_acc_json_and_an_ods_file(tmp_path,
                                                                           monkeypatch,
                                                                           ods_file):
    """root.ods is the acceptance case; any of the four is ignored beside acc.json."""
    _write_ods_case(tmp_path / "ods")
    current = tmp_path / "data" / "input" / "acc" / "toy" / "current"
    _write_json_case(current)
    (current / ods_file).write_bytes((tmp_path / "ods" / ods_file).read_bytes())
    with pytest.raises(ValueError, match=f"acc.json and \\['{ods_file}'\\]"):
        _run_acc(monkeypatch, tmp_path, tmp_path / "data")
    assert not (tmp_path / "data" / "proc" / "acc" / "toy").exists()
