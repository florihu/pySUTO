"""test_copper_stage1.py — copper's Stage 1 hook (#109) and its steps table (#247).

The hook's ordering and wiring are checked with stubs for the script runner and for
``run_feed``; no real data is read. The table's execution and its guards are checked on
small tables of stub scripts under ``tmp_path``. The registry's sha256 rule, which lets a
rebuild leave every input version alone, is checked on a toy feed input.
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

import copper_case  # noqa: F401  (puts scripts/ on sys.path, #189)
import copper_stage1
from copper_case import copper
from copper_stage1 import Step, StepOrderError
from pysuto.input_registry import InputRegistries


@pytest.fixture
def calls(monkeypatch):
    log = []
    monkeypatch.setattr(copper_stage1, "_run_script",
                        lambda script, *args, data_dir:
                            log.append(("script", script, args)))

    def fake_run_feed(spec, acc_id, data_dir, run_log):
        log.append(("feed", spec.feed_id, data_dir))
        return SimpleNamespace(run_id=f"feed_{spec.feed_id}_x")

    monkeypatch.setattr(copper_stage1, "run_feed", fake_run_feed)
    return log


def _icsg_parents(root, baci_version):
    d = root / "input" / "feed" / "icsg" / "current"
    d.mkdir(parents=True, exist_ok=True)
    (d / "parents.json").write_text(json.dumps({"inputs": {"feed": {"baci": baci_version}}}))
    (root / "input" / "feed" / "baci" / f"v{baci_version}").mkdir(parents=True, exist_ok=True)


def test_the_hook_runs_the_load_bearing_order_on_the_given_data_dir(calls, tmp_path):
    _icsg_parents(tmp_path, 28)
    ids = copper_stage1.run_stage1(str(tmp_path))
    d = str(tmp_path)
    assert calls == [
        ("script", "build_baci_reexport.py", ("--source-version", "28", "--data-dir", d)),
        ("feed", "baci", d),
        ("script", "build_trade_shares.py", ("--data-dir", d)),
        ("feed", "icsg", d),
        ("feed", "crude_ore", d),
    ]
    assert ids == {"baci": "feed_baci_x", "icsg": "feed_icsg_x",
                   "crude_ore": "feed_crude_ore_x"}


def test_copper_declares_the_hook_and_the_feed_step_s_child_reaches_it(calls, tmp_path):
    """The feed step runs in a child (#186): its entry point calls the hook of the case
    the reference names, in the order of the hook."""
    from pysuto._step import StepSpec, run_spec
    _icsg_parents(tmp_path, 28)
    assert copper.CASE.stage1 is not None
    out = run_spec(StepSpec(step="feed", case=copper.__file__, label="l", upstream=None,
                            data_dir=str(tmp_path), config=None))
    assert [c[1] for c in calls if c[0] == "feed"] == ["baci", "icsg", "crude_ore"]
    assert out == "feed_baci_x\nfeed_icsg_x\nfeed_crude_ore_x"


def test_a_feed_start_hands_the_case_reference_to_the_feed_child(tmp_path, monkeypatch,
                                                                 capsys):
    from pysuto.__main__ import main
    from pysuto.pipeline import Pipeline
    seen = {}

    def launch(self, step, spec):
        seen.update(step=step, spec=spec)
        return "feed_baci_x\nfeed_icsg_x\nfeed_crude_ore_x"

    monkeypatch.setattr(Pipeline, "_launch", launch)
    monkeypatch.chdir(tmp_path)
    assert main(["run", "--case", copper.__file__, "--from", "feed", "--to", "feed",
                 "--data-dir", str(tmp_path / "d")]) == 0
    assert seen["step"] == "feed" and seen["spec"].case == copper.__file__
    assert "feed_baci_x feed_icsg_x feed_crude_ore_x" in capsys.readouterr().out


def test_a_failed_script_raises_with_its_log_tail(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(copper_stage1, "_SCRIPTS_DIR", tmp_path)
    (tmp_path / "boom.py").write_text("import sys\nprint('why')\nsys.exit(3)\n")
    with pytest.raises(RuntimeError, match="boom.py exited 3(.|\n)*why"):
        copper_stage1._run_script("boom.py", data_dir=str(tmp_path))


def test_the_build_scripts_take_a_data_dir(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
    import build_baci_reexport as R
    import build_trade_shares as T
    for mod, names in ((R, ("_INPUT_ROOT", "OUT_DIR")),
                       (T, ("_INPUT_ROOT", "OUT_DIR", "ACC_DIR", "FEED_REG"))):
        for n in names:                       # restore the module's paths afterwards
            monkeypatch.setattr(mod, n, getattr(mod, n))
        mod.set_data_dir(str(tmp_path))
        assert mod._INPUT_ROOT == str(tmp_path / "input")
        assert mod.OUT_DIR.startswith(str(tmp_path / "input"))
    assert T.FEED_REG == str(tmp_path / "proc" / "feed" / "registry")
    assert T.ACC_DIR == str(tmp_path / "proc" / "acc")


def test_the_hook_nets_the_baci_version_the_icsg_input_was_parsed_against(tmp_path):
    _icsg_parents(tmp_path, 28)
    assert copper_stage1.baci_source_version(str(tmp_path)) == 28


def test_the_hook_refuses_an_icsg_input_that_records_no_baci_version(tmp_path):
    with pytest.raises(ValueError, match="records no BACI version"):
        copper_stage1.baci_source_version(str(tmp_path))


def test_a_byte_identical_rebuild_of_a_feed_input_bumps_no_version(tmp_path):
    cur = tmp_path / "feed" / "baci" / "current"
    cur.mkdir(parents=True)
    (cur / "values.csv").write_text("a,b\n1,2\n")
    (cur / "conc.xlsx").write_bytes(b"x")
    (cur / "meta.xlsx").write_bytes(b"y")
    assert InputRegistries.initialize(root=tmp_path).feed.entry("baci")["version"] == 1
    (cur / "values.csv").write_text("a,b\n1,2\n")           # rewritten, same bytes
    assert InputRegistries.initialize(root=tmp_path).feed.entry("baci")["version"] == 1
    (cur / "values.csv").write_text("a,b\n1,3\n")
    assert InputRegistries.initialize(root=tmp_path).feed.entry("baci")["version"] == 2


# ---------------------------------------------------------------------------
# The steps table (#247): one source of the order, its guards by name
# ---------------------------------------------------------------------------

def _names(steps=None):
    return [s.name for s in (steps or copper_stage1.STEPS)]


def test_the_table_holds_the_load_bearing_order_once():
    assert _names() == [
        "baci_parse", "register_gross_baci", "icsg_clean", "build_baci_reexport",
        "baci_feed", "build_trade_shares", "icsg_feed", "crude_ore_feed", "build_ore_grade"]
    assert [s.name for s in copper_stage1.STEPS if s.how == "manual"] == [
        "baci_parse", "register_gross_baci", "icsg_clean", "build_ore_grade"]
    copper_stage1.validate(copper_stage1.STEPS)


def test_the_guards_of_53_and_63_sit_on_the_steps_that_refuse():
    by = {s.name: s for s in copper_stage1.STEPS}
    assert "#63" in by["build_baci_reexport"].guard
    assert "#53" in by["icsg_feed"].guard


def test_a_step_that_reads_what_only_a_later_step_writes_fails_by_name():
    steps = (Step("late_reader", "script", "a.py", reads=("x",), writes=()),
             Step("writer", "script", "b.py", reads=(), writes=("x",)))
    with pytest.raises(StepOrderError, match="'late_reader'.*'x'.*'writer'"):
        copper_stage1.validate(steps)


def test_an_artifact_no_step_writes_is_an_external_input():
    copper_stage1.validate((Step("a", "script", "a.py", reads=("raw",), writes=("x",)),))


def test_a_carried_read_is_not_ordered():
    """build_ore_grade feeds icsg_feed from the previous run: a loop, not an order."""
    copper_stage1.validate((Step("icsg_feed", "script", "a.py", reads=(), writes=("f",),
                                 carries=("grade",)),
                            Step("build_ore_grade", "manual", "b.py", reads=("f",),
                                 writes=("grade",))))


def test_a_duplicate_step_name_is_refused():
    steps = (Step("a", "script", "a.py", reads=(), writes=()),
             Step("a", "script", "b.py", reads=(), writes=()))
    with pytest.raises(StepOrderError, match="'a'.*twice"):
        copper_stage1.validate(steps)


def _stub(tmp_path, name):
    (tmp_path / name).write_text(
        "import sys\nopen(sys.argv[1], 'a').write(__file__.split('/')[-1] + '\\n')\n")


def test_the_executor_runs_the_automatic_steps_in_table_order_as_scripts(tmp_path, monkeypatch):
    monkeypatch.setattr(copper_stage1, "_SCRIPTS_DIR", tmp_path)
    trace = tmp_path / "trace.txt"
    for n in ("one.py", "two.py"):
        _stub(tmp_path, n)
    steps = (Step("one", "script", "one.py", reads=(), writes=("x",),
                  args=lambda d: (str(trace),)),
             Step("by_hand", "manual", "hand.py", reads=("x",), writes=("y",)),
             Step("two", "script", "two.py", reads=("x",), writes=("z",),
                  args=lambda d: (str(trace),)))
    copper_stage1.run_steps(steps, str(tmp_path / "d"))
    assert trace.read_text().split() == ["one.py", "two.py"]


def test_a_manual_step_whose_check_fails_stops_the_run_before_any_script(tmp_path, monkeypatch):
    monkeypatch.setattr(copper_stage1, "_SCRIPTS_DIR", tmp_path)
    trace = tmp_path / "trace.txt"
    _stub(tmp_path, "one.py")

    def missing(data_dir):
        raise StepOrderError("stage 1: step 'by_hand' was skipped: no y")

    steps = (Step("one", "script", "one.py", reads=(), writes=("x",),
                  args=lambda d: (str(trace),)),
             Step("by_hand", "manual", "hand.py", reads=(), writes=("y",), check=missing))
    with pytest.raises(StepOrderError, match="'by_hand' was skipped"):
        copper_stage1.run_steps(steps, str(tmp_path / "d"))
    assert not trace.exists()


def test_a_reordered_table_is_refused_before_any_script_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(copper_stage1, "_SCRIPTS_DIR", tmp_path)
    trace = tmp_path / "trace.txt"
    _stub(tmp_path, "one.py")
    steps = (Step("reader", "script", "one.py", reads=("x",), writes=(),
                  args=lambda d: (str(trace),)),
             Step("writer", "script", "one.py", reads=(), writes=("x",),
                  args=lambda d: (str(trace),)))
    with pytest.raises(StepOrderError, match="'reader'"):
        copper_stage1.run_steps(steps, str(tmp_path / "d"))
    assert not trace.exists()


def test_the_hook_refuses_an_unregistered_gross_baci_version_by_step_name(calls, tmp_path):
    _icsg_parents(tmp_path, 28)
    (tmp_path / "input" / "feed" / "baci" / "v28").rmdir()
    with pytest.raises(StepOrderError, match="'register_gross_baci'.*v28"):
        copper_stage1.run_stage1(str(tmp_path))
    assert calls == []


def test_the_hook_refuses_a_missing_icsg_clean_by_step_name(calls, tmp_path):
    with pytest.raises(StepOrderError, match="'icsg_clean'.*icsg_clean --baci-version"):
        copper_stage1.run_stage1(str(tmp_path))
    assert calls == []


README_BEGIN = "<!-- stage1-table:begin -->"
README_END = "<!-- stage1-table:end -->"


def test_scripts_readme_holds_the_table_as_rendered():
    from pathlib import Path
    text = (Path(copper_stage1.__file__).parent / "README.md").read_text(encoding="utf-8")
    body = text.split(README_BEGIN)[1].split(README_END)[0].strip()
    assert body == copper_stage1.render_table(copper_stage1.STEPS).strip()


def test_a_feed_driver_takes_its_description_and_lock_name_from_the_table():
    by = {s.name: s for s in copper_stage1.STEPS}
    step = by["icsg_feed"]
    assert step.spec is copper_stage1.ICSG_SPEC and step.how == "feed"
    text = copper_stage1.driver_description(step)
    assert "config/config.yaml" in text and "#53" in text and "build_trade_shares" in text
