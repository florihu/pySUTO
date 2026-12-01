"""test_prune_runs.py
==================
``tools/prune_runs.py`` deletes only the run ids it is given, and only with ``--yes``:
any other call, ``--help`` and an unknown flag among them, deletes nothing.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import prune_runs as P  # noqa: E402

from pysuto.registry import LockHeld, stage_lock


def _tree(tmp_path) -> str:
    """A data dir with two const runs and one opt run, each indexed in its registry."""
    data = tmp_path / "data"
    runs = {"const": ["const_20260101_000000_aaaaaaaa", "const_20260102_000000_bbbbbbbb"],
            "opt":   ["opt_20260101_000000_cccccccc"]}
    for stage, ids in runs.items():
        for rid in ids:
            d = data / "proc" / stage / rid
            d.mkdir(parents=True)
            (d / "metadata.json").write_text("{}")
            (d / "blob.npz").write_bytes(b"x" * 1000)
        (data / "proc" / stage / "registry.json").write_text(
            json.dumps({"runs": {rid: {"label": rid} for rid in ids}}))
    return str(data)


def _runs(data: str, stage: str) -> list:
    with open(os.path.join(data, "proc", stage, "registry.json")) as fh:
        return sorted(json.load(fh)["runs"])


def _dirs(data: str, stage: str) -> list:
    root = os.path.join(data, "proc", stage)
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


A, B = "const_20260101_000000_aaaaaaaa", "const_20260102_000000_bbbbbbbb"


def test_help_prints_usage_and_deletes_nothing(tmp_path, capsys):
    data = _tree(tmp_path)
    with pytest.raises(SystemExit) as exc:
        P.main(["--help"])
    assert exc.value.code == 0
    assert "--yes" in capsys.readouterr().out
    assert _dirs(data, "const") == [A, B]


def test_an_unknown_flag_is_refused_and_deletes_nothing(tmp_path):
    data = _tree(tmp_path)
    with pytest.raises(SystemExit) as exc:
        P.main(["--data-dir", data, "--dry-run", A])
    assert exc.value.code == 2
    assert _dirs(data, "const") == [A, B]


def test_without_yes_it_lists_the_runs_and_deletes_nothing(tmp_path, capsys):
    data = _tree(tmp_path)
    P.main(["--data-dir", data, A])
    out = capsys.readouterr().out
    assert A in out and "nothing deleted" in out
    assert _dirs(data, "const") == [A, B] and _runs(data, "const") == [A, B]


def test_with_yes_it_deletes_exactly_the_named_runs(tmp_path):
    data = _tree(tmp_path)
    P.main(["--data-dir", data, "--yes", A])
    assert _dirs(data, "const") == [B] and _runs(data, "const") == [B]
    assert _dirs(data, "opt") == ["opt_20260101_000000_cccccccc"]
    assert not os.path.exists(os.path.join(data, "proc", ".stage.lock"))


def test_a_run_that_is_not_on_disk_stops_the_call_before_anything_is_deleted(tmp_path):
    data = _tree(tmp_path)
    with pytest.raises(SystemExit) as exc:
        P.main(["--data-dir", data, "--yes", A, "const_20260103_000000_dddddddd"])
    assert exc.value.code == 2
    assert _dirs(data, "const") == [A, B]


def test_a_name_that_is_no_run_id_is_refused(tmp_path):
    data = _tree(tmp_path)
    with pytest.raises(SystemExit) as exc:
        P.main(["--data-dir", data, "--yes", "registry.json"])
    assert exc.value.code == 2
    assert _dirs(data, "const") == [A, B]


def test_a_held_stage_lock_refuses_the_deletion(tmp_path):
    data = _tree(tmp_path)
    proc = os.path.join(data, "proc")
    lock = os.path.join(proc, ".stage.lock")
    with open(lock, "w") as fh:                       # a live holder: this process's parent
        json.dump({"pid": os.getppid(), "driver": "opt", "started_at": "now"}, fh)
    with pytest.raises(LockHeld):
        P.main(["--data-dir", data, "--yes", A])
    assert _dirs(data, "const") == [A, B]
    os.remove(lock)
    with stage_lock("check", root=proc):              # the lock is free again
        pass
