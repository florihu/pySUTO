"""The builders' run context, on a toy data dir in ``tmp_path`` (#248).

``BuilderRun`` owns what the three Stage 1 builders and ``icsg_clean`` shared: the data
dir's paths, the read-only versus registering registry views, the stage lock, the newest
feed run, the #53 guard and the ``parents.json`` write. No module global holds a path.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

import copper_case  # noqa: F401  (puts scripts/ on sys.path, #189)
from feedprep.run_context import BuilderRun
from pysuto.input_registry import InputRegistries
from pysuto.registry import LockHeld

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lock_holder import held_by_another_thread  # noqa: E402


def _registered(root, feeds=("baci", "icsg"), params=("conc", "eff")):
    for kind, ids, name in (("feed", feeds, "values.csv"), ("params", params, "params.csv")):
        for id_ in ids:
            f = root / kind / id_ / "current" / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("x\n1\n")
    return InputRegistries.initialize(root=root)


def _feed_run(data, label, stamp, baci_version=None, froot=None):
    run = data / "proc" / "feed" / "registry" / f"feed_{label}_{stamp}"
    run.mkdir(parents=True)
    if baci_version is not None:
        (run / "metadata.json").write_text(json.dumps(
            {"parents": {"inputs": {"feed": {"id": "baci", "version": baci_version}}}}))
    if froot is not None:
        np.savez(run / "result.npz", F_root=np.array([froot]))
    return run


def test_the_paths_follow_the_data_dir(tmp_path):
    run = BuilderRun(str(tmp_path))
    assert run.input_root == str(tmp_path / "input")
    assert run.proc_root == str(tmp_path / "proc")
    assert run.acc_dir == str(tmp_path / "proc" / "acc")
    assert run.feed_registry == str(tmp_path / "proc" / "feed" / "registry")
    assert run.current_dir("params", "ore_grade") == str(
        tmp_path / "input" / "params" / "ore_grade" / "current")


def test_two_runs_hold_their_own_paths(tmp_path):
    a, b = BuilderRun(str(tmp_path / "a")), BuilderRun(str(tmp_path / "b"))
    assert a.input_root != b.input_root and a.feed_registry != b.feed_registry


def test_a_lookup_never_versions_an_edited_current_but_register_does(tmp_path):
    root = tmp_path / "input"
    _registered(root)
    run = BuilderRun(str(tmp_path))
    (root / "params" / "eff" / "current" / "params.csv").write_text("x\n2\n")
    assert run.inputs().params.entry("eff")["version"] == 1
    assert run.register().params.entry("eff")["version"] == 2


def test_the_lock_is_the_stage_lock_of_the_data_dir(tmp_path):
    run = BuilderRun(str(tmp_path))
    with held_by_another_thread(str(tmp_path / "proc"), "build_trade_shares"):
        assert (tmp_path / "proc" / ".stage.lock").is_file()
        with pytest.raises(LockHeld, match="build_trade_shares"):
            with run.lock("build_ore_grade"):
                pass
    assert not (tmp_path / "proc" / ".stage.lock").exists()
    with run.lock("build_trade_shares"):                  # the hold of this run
        assert (tmp_path / "proc" / ".stage.lock").is_file()
    assert not (tmp_path / "proc" / ".stage.lock").exists()


def test_the_newest_feed_run_supplies_the_froot_and_its_id(tmp_path):
    for stamp, v in (("20261101_100000_aaaaaaaa", 1.0), ("20261102_100000_bbbbbbbb", 2.0)):
        _feed_run(tmp_path, "icsg", stamp, froot=v)
    run = BuilderRun(str(tmp_path))
    run_id, froot = run.feed_froot("icsg")
    assert run_id == "feed_icsg_20261102_100000_bbbbbbbb" and froot.tolist() == [2.0]
    with pytest.raises(FileNotFoundError, match="feed_crude_ore_"):
        run.feed_froot("crude_ore")


def test_a_feed_run_built_from_the_input_in_force_passes(tmp_path):
    _registered(tmp_path / "input")
    _feed_run(tmp_path, "baci", "20261019_100000_aaaaaaaa", 1)
    BuilderRun(str(tmp_path)).check_feed_current("baci")


def test_an_input_registered_after_its_feed_ran_is_refused(tmp_path):
    """The guard of #53 compares the version the run was built from, not the run's id."""
    root = tmp_path / "input"
    _registered(root)
    _feed_run(tmp_path, "baci", "20261019_100000_aaaaaaaa", 1)
    (root / "feed" / "baci" / "current" / "values.csv").write_text("x\n2\n")
    InputRegistries.initialize(root=root)                        # baci v2
    with pytest.raises(ValueError, match="rerun baci_feed first"):
        BuilderRun(str(tmp_path)).check_feed_current("baci")


def test_the_parents_record_is_written_sorted_beside_the_params(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    record = {"upstream": {"feed_run_ids": ["feed_baci_a"]}, "inputs": {"params": {"eff": 1}}}
    assert BuilderRun(str(tmp_path)).write_parents(str(out), record) == record
    text = (out / "parents.json").read_text()
    assert json.loads(text) == record
    assert text == json.dumps(record, indent=2, sort_keys=True)
