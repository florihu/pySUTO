"""test_stage_functions_lock.py
===============================
Every stage function holds the stage lock of its data dir: a notebook, the toy's
chain and ``python -m pysuto <step>`` get the no-two-drivers invariant from the function,
not from a caller that may skip it.
"""
from __future__ import annotations

import os
import subprocess
import sys
import types

import pytest

from pysuto import stages
from pysuto.registry import LockHeld, lock as lock_mod, stage_lock
from pysuto.tutorial.toy import ToyRun

_HOLDER = ("import sys, time; from pysuto.registry import stage_lock\n"
           "with stage_lock('held_by_process', root=sys.argv[1]):\n"
           "    print('held', flush=True); sys.stdin.readline()\n")


def _env():
    src = os.path.dirname(os.path.dirname(os.path.abspath(stages.__file__)))
    old = os.environ.get("PYTHONPATH", "")
    return dict(os.environ, PYTHONPATH=src + os.pathsep + old)


class _Holder:
    """A live process that holds ``<data_dir>/proc/.stage.lock`` until closed."""

    def __init__(self, data_dir):
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _HOLDER, os.path.join(str(data_dir), "proc")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=_env())
        assert self.proc.stdout.readline().strip() == "held"

    def close(self):
        self.proc.stdin.write("\n")
        self.proc.stdin.close()
        self.proc.wait(timeout=30)
        self.proc.stdout.close()


@pytest.fixture
def holder(tmp_path):
    h = _Holder(tmp_path)
    yield h
    h.close()


# (function, positional arguments the body never reads: the lock is taken first)
STAGE_CALLS = [
    (stages.run_feed, (None,)), (stages.run_imp, (None, [], "x")),
    (stages.run_const, (None, "i", "x")), (stages.run_opt, (None, "c", "x")),
    (stages.run_uncprop, (None, "o", "x")), (stages.run_psut, (None, "o", "x"))]


@pytest.mark.parametrize("fn, args", STAGE_CALLS,
                         ids=[f.__name__ for f, _ in STAGE_CALLS])
def test_a_stage_function_is_refused_while_another_process_holds_the_lock(
        fn, args, tmp_path, holder):
    with pytest.raises(LockHeld, match="held_by_process"):
        fn(*args, data_dir=str(tmp_path))


@pytest.mark.parametrize("stage", ["stage1", "stage4", "stage5", "stage6"])
def test_a_toy_stage_is_refused_while_another_process_holds_the_lock(
        stage, tmp_path, holder):
    with pytest.raises(LockHeld, match="held_by_process"):
        getattr(ToyRun(tmp_path), stage)()


def test_a_stage_function_holds_the_lock_for_its_call_and_releases_it(
        tmp_path, monkeypatch):
    lock = tmp_path / "proc" / lock_mod.LOCK_NAME
    seen = {}

    def hook(data_dir):
        seen["held"] = lock.is_file()
        return {"x": "feed_x"}

    case = types.SimpleNamespace(stage1=hook)
    assert stages.run_feed(case, data_dir=str(tmp_path)) == "feed_x"
    assert seen["held"] and not lock.exists()


def test_a_stage_called_inside_a_hold_of_the_same_thread_re_enters_it(tmp_path):
    root = str(tmp_path / "proc")
    case = types.SimpleNamespace(stage1=lambda d: {"x": "feed_x"})
    with stage_lock("chain", root=root) as path:
        assert stages.run_feed(case, data_dir=str(tmp_path)) == "feed_x"
        assert os.path.exists(path)            # the nested call left the outer hold
    assert not os.path.exists(path)


def test_the_stage_s_data_dir_defaults_to_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    case = types.SimpleNamespace(stage1=lambda d: {"x": d})
    assert stages.run_feed(case) == "data"
    assert os.path.isdir(tmp_path / "data" / "proc")


def test_a_process_the_stage_starts_joins_its_hold(tmp_path, monkeypatch):
    """Copper's Stage 1 hook starts builder scripts that take the stage lock; the feed
    stage holds it and its children join that hold (#279)."""
    monkeypatch.delenv(lock_mod.HOLDER_ENV, raising=False)
    proc = str(tmp_path / "proc")
    child = ("import sys; from pysuto.registry import stage_lock\n"
             "with stage_lock('build_trade_shares', root=sys.argv[1]): pass\n")

    def hook(data_dir):
        done = subprocess.run([sys.executable, "-c", child, proc], env=_env(),
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return {"x": "feed_x"}

    case = types.SimpleNamespace(stage1=hook)
    assert stages.run_feed(case, data_dir=str(tmp_path)) == "feed_x"
    assert lock_mod.HOLDER_ENV not in os.environ
    assert not os.path.exists(os.path.join(proc, lock_mod.LOCK_NAME))


def test_a_second_thread_is_refused_inside_a_decorated_stage_call(tmp_path):
    """``children_join`` exports this process's pid for the processes the stage starts;
    another thread of the same process holds nothing and is still refused."""
    import threading
    from pysuto.registry import stage_locked
    inside, release, refused = threading.Event(), threading.Event(), []

    @stage_locked("held_by_thread", lambda args: str(tmp_path / "proc"))
    def stage():
        inside.set()
        release.wait(timeout=10)

    def other():
        try:
            with stage_lock("late", root=str(tmp_path / "proc")):
                pass
        except LockHeld as exc:
            refused.append(str(exc))

    holder = threading.Thread(target=stage)
    holder.start()
    try:
        assert inside.wait(timeout=10)
        second = threading.Thread(target=other)
        second.start()
        second.join()
    finally:
        release.set()
        holder.join()
    assert len(refused) == 1 and "held_by_thread" in refused[0]


def test_a_pipeline_stops_with_the_holder_named_when_another_process_holds_the_lock(
        tmp_path, holder, monkeypatch):
    """Each step's child refuses; the run stops with ``StepFailed`` naming the holder."""
    from pysuto.pipeline import Pipeline, StepFailed
    monkeypatch.delenv(lock_mod.HOLDER_ENV, raising=False)
    pipe = Pipeline(steps=("feed",), cwd=str(tmp_path), case="toy",
                    data_dir=str(tmp_path))
    with pytest.raises(StepFailed, match="held_by_process"):
        pipe.run({}, label="locked")
