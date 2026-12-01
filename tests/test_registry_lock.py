"""test_registry_lock.py
=======================
The stage lock's exclusive create on Windows (#338): a file that another process is
deleting refuses an ``O_EXCL`` create with ``PermissionError``, not ``FileExistsError``,
and the lock reads that as a taken name, so a racing taker is refused, not crashed.
"""
from __future__ import annotations

import json
import os

import pytest

from pysuto.registry import LockHeld, lock as lock_mod, stage_lock


def _being_deleted(monkeypatch, name):
    """``os.open`` of *name* fails as Windows fails it while the file is deleted."""
    real_open = os.open

    def fake_open(path, flags, *args):
        if os.path.basename(path) == name:
            raise PermissionError(13, "Permission denied", path)
        return real_open(path, flags, *args)

    monkeypatch.setattr(os, "open", fake_open)


def test_a_guard_being_deleted_refuses_the_taker_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(lock_mod, "_WINDOWS", True)
    stale = {"pid": 999999, "driver": "run_solver", "started_at": "then"}
    (tmp_path / ".stage.lock").write_text(json.dumps(stale))
    _being_deleted(monkeypatch, ".stage.lock.takeover")
    with pytest.raises(LockHeld, match="being taken over by another driver"):
        lock_mod._take_over(str(tmp_path / ".stage.lock"), 999999, "late")
    assert json.loads((tmp_path / ".stage.lock").read_text()) == stale


def test_a_lock_being_deleted_refuses_the_driver_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(lock_mod, "_WINDOWS", True)
    _being_deleted(monkeypatch, ".stage.lock")
    assert lock_mod._create(str(tmp_path / ".stage.lock"), "late") is False
    with pytest.raises(LockHeld, match="names no holder yet"):
        with stage_lock("late", root=str(tmp_path)):
            pass


def test_elsewhere_a_permission_error_on_the_lock_is_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(lock_mod, "_WINDOWS", False)
    _being_deleted(monkeypatch, ".stage.lock")
    with pytest.raises(PermissionError):
        lock_mod._create(str(tmp_path / ".stage.lock"), "late")


def _open_for_a_while(monkeypatch, name, times):
    """``os.remove`` of *name* fails *times* times as Windows fails it while another
    thread or process has the file open, then succeeds."""
    real_remove, left = os.remove, [times]

    def fake_remove(path, *args, **kwargs):
        if os.path.basename(path) == name and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "The process cannot access the file", path)
        return real_remove(path, *args, **kwargs)

    monkeypatch.setattr(os, "remove", fake_remove)
    monkeypatch.setattr(lock_mod, "_REMOVE_WAIT_S", 0.001)
    return left


def test_a_stale_lock_another_reader_holds_open_is_taken_over_on_windows(tmp_path,
                                                                        monkeypatch):
    monkeypatch.setattr(lock_mod, "_WINDOWS", True)
    (tmp_path / ".stage.lock").write_text(
        json.dumps({"pid": 999999, "driver": "run_solver", "started_at": "then"}))
    left = _open_for_a_while(monkeypatch, ".stage.lock", 3)
    lock_mod._take_over(str(tmp_path / ".stage.lock"), 999999, "late")
    assert left[0] == 0
    assert json.loads((tmp_path / ".stage.lock").read_text())["driver"] == "late"
    assert not (tmp_path / ".stage.lock.takeover").exists()


def test_a_released_lock_another_reader_holds_open_is_removed_on_windows(tmp_path,
                                                                        monkeypatch):
    monkeypatch.setattr(lock_mod, "_WINDOWS", True)
    left = _open_for_a_while(monkeypatch, ".stage.lock", 3)
    with stage_lock("driver", root=str(tmp_path)):
        pass
    assert left[0] == 0 and not (tmp_path / ".stage.lock").exists()


def test_elsewhere_a_permission_error_on_removal_is_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(lock_mod, "_WINDOWS", False)
    (tmp_path / ".stage.lock").write_text(
        json.dumps({"pid": 999999, "driver": "run_solver", "started_at": "then"}))
    _open_for_a_while(monkeypatch, ".stage.lock", 1)
    with pytest.raises(PermissionError):
        lock_mod._take_over(str(tmp_path / ".stage.lock"), 999999, "late")


_CHILD = ("import sys; from pysuto.registry import stage_lock\n"
          "with stage_lock('builder', root=sys.argv[1]): pass\n")


def _child_takes_the_lock(root):
    import subprocess
    import sys
    return subprocess.run([sys.executable, "-c", _CHILD, str(root)],
                          capture_output=True, text=True)


def test_a_process_started_inside_children_join_joins_the_hold(tmp_path, monkeypatch):
    """A driver that holds the lock itself lets the processes it starts join its hold."""
    monkeypatch.delenv(lock_mod.HOLDER_ENV, raising=False)
    with stage_lock("feed", root=str(tmp_path)) as path, lock_mod.children_join(path):
        done = _child_takes_the_lock(tmp_path)
        assert done.returncode == 0, done.stderr
        assert os.path.exists(tmp_path / lock_mod.LOCK_NAME)
    assert not os.path.exists(tmp_path / lock_mod.LOCK_NAME)
    assert lock_mod.HOLDER_ENV not in os.environ


def test_without_children_join_a_started_process_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv(lock_mod.HOLDER_ENV, raising=False)
    with stage_lock("feed", root=str(tmp_path)):
        done = _child_takes_the_lock(tmp_path)
    assert done.returncode != 0 and "LockHeld" in done.stderr
