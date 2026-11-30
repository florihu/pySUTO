"""test_copper_stage1.py — copper's Stage 1 hook and its steps table.

The hook's ordering and wiring are checked with stubs for the script runner and for
``run_feed``; no real data is read. The table's execution and its guards are checked on
small tables of stub scripts under ``tmp_path``. The registry's sha256 rule, which lets a
rebuild leave every input version alone, is checked on a toy feed input.
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

import copper_case  # noqa: F401  (puts scripts/ on sys.path, #189)
import copper_stage1
from copper_case import copper
from copper_stage1 import Kind, Step, StepOrderError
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
    record = {"inputs": {"feed": {"baci": baci_version}}}
    (d / "parents.json").write_text(json.dumps(record))
    gross = root / "input" / "feed" / "baci" / f"v{baci_version}"
    gross.mkdir(parents=True, exist_ok=True)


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
# The steps table: one source of the order, its guards by name
# ---------------------------------------------------------------------------

def _script(name, reads=(), writes=(), **kw):
    return Step(name, Kind.SCRIPT, f"{name}.py", reads=reads, writes=writes,
                script=f"{name}.py", args=kw.pop("args", lambda d: ()), **kw)


def test_the_shipped_table_validates():
    copper_stage1.validate(copper_stage1.STEPS)


def test_the_table_holds_the_load_bearing_order_once():
    names = [s.name for s in copper_stage1.STEPS]
    assert names == [
        "baci_parse", "register_gross_baci", "icsg_clean", "build_baci_reexport",
        "baci_feed", "build_trade_shares", "icsg_feed", "crude_ore_feed",
        "build_ore_grade"]
    assert [s.name for s in copper_stage1.STEPS if s.how is Kind.MANUAL] == [
        "baci_parse", "register_gross_baci", "icsg_clean", "build_ore_grade"]


def test_the_stale_input_guards_sit_on_the_steps_that_refuse():
    by = {s.name: s for s in copper_stage1.STEPS}
    assert "another BACI version" in by["build_baci_reexport"].guard
    assert "another BACI feed run" in by["icsg_feed"].guard
    assert "older baci input" in by["build_trade_shares"].guard


def test_no_row_of_the_table_cites_an_issue_number():
    import re
    text = copper_stage1.render_table(copper_stage1.STEPS)
    assert not re.search(r"#\d+", text)


def test_a_step_that_reads_what_only_a_later_step_writes_fails_by_name():
    steps = (_script("late_reader", reads=("x",)), _script("writer", writes=("x",)))
    with pytest.raises(StepOrderError, match="'late_reader'.*'x'.*'writer'"):
        copper_stage1.validate(steps, external=())


def test_a_read_that_no_step_writes_and_the_table_does_not_declare_is_a_typo():
    steps = (_script("a", reads=("raw",), writes=("x",)),)
    copper_stage1.validate(steps, external=("raw",))
    with pytest.raises(StepOrderError, match="'a' reads 'raw'.*typo"):
        copper_stage1.validate(steps, external=())


def test_a_carried_read_is_not_ordered_but_must_be_written():
    """build_ore_grade feeds icsg_feed from the previous run: a loop, not an order."""
    loop = (_script("icsg_feed", writes=("f",), carries=("grade",)),
            Step("build_ore_grade", Kind.MANUAL, "b.py", reads=("f",), writes=("grade",)))
    copper_stage1.validate(loop, external=())
    with pytest.raises(StepOrderError, match="carries 'grade'"):
        copper_stage1.validate(loop[:1], external=())


def test_the_ore_grade_loop_is_marked_on_both_rows_of_the_rendered_table():
    text = copper_stage1.render_table(copper_stage1.STEPS)
    assert "params:ore_grade (previous build)" in text
    assert "params:ore_grade (read by icsg_feed on its next build)" in text


def test_a_duplicate_step_name_is_refused():
    with pytest.raises(StepOrderError, match="'a'.*twice"):
        copper_stage1.validate((_script("a"), _script("a")), external=())


@pytest.mark.parametrize("step, match", [
    (Step("s", Kind.SCRIPT, "s.py", (), (), script="s.py"), "no args"),
    (Step("s", Kind.SCRIPT, "s.py", (), (), args=lambda d: ()), "no script"),
    (Step("f", Kind.FEED, "f.py", (), ()), "no spec"),
    (Step("f", Kind.FEED, "f.py", (), (), spec=copper_stage1.BACI_FEED,
          script="f.py"), "must not have script"),
    (Step("m", Kind.MANUAL, "m.py", (), (), spec=copper_stage1.BACI_FEED),
     "must not have spec"),
    (Step("k", "script", "k.py", (), ()), "no kind"),
])
def test_the_fields_of_a_step_must_fit_its_kind(step, match):
    with pytest.raises(StepOrderError, match=match):
        copper_stage1.validate((step,), external=())


def _stub(tmp_path, name):
    (tmp_path / name).write_text(
        "import sys\nopen(sys.argv[1], 'a').write(__file__.split('/')[-1] + '\\n')\n")


def _traced(tmp_path, name, **kw):
    trace = tmp_path / "trace.txt"
    return Step(name, Kind.SCRIPT, f"{name}.py", reads=kw.pop("reads", ()),
                writes=kw.pop("writes", ()), script=f"{name}.py",
                args=lambda d: (str(trace),), **kw)


def test_the_executor_runs_the_automatic_steps_in_table_order_as_scripts(
        tmp_path, monkeypatch):
    monkeypatch.setattr(copper_stage1, "_SCRIPTS_DIR", tmp_path)
    for n in ("one", "two"):
        _stub(tmp_path, f"{n}.py")
    steps = (_traced(tmp_path, "one", writes=("x",)),
             Step("by_hand", Kind.MANUAL, "hand.py", reads=("x",), writes=("y",)),
             _traced(tmp_path, "two", reads=("x",), writes=("z",)))
    copper_stage1.run_steps(steps, str(tmp_path / "d"))
    assert (tmp_path / "trace.txt").read_text().split() == ["one.py", "two.py"]


def test_a_manual_step_whose_check_fails_stops_the_run_before_any_script(
        tmp_path, monkeypatch):
    monkeypatch.setattr(copper_stage1, "_SCRIPTS_DIR", tmp_path)
    _stub(tmp_path, "one.py")

    def missing(data_dir):
        raise StepOrderError("stage 1: step 'by_hand' was skipped: no y")

    steps = (_traced(tmp_path, "one", writes=("x",)),
             Step("by_hand", Kind.MANUAL, "hand.py", reads=(), writes=("y",),
                  check=missing))
    with pytest.raises(StepOrderError, match="'by_hand' was skipped"):
        copper_stage1.run_steps(steps, str(tmp_path / "d"))
    assert not (tmp_path / "trace.txt").exists()


def test_a_reordered_table_is_refused_before_any_script_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(copper_stage1, "_SCRIPTS_DIR", tmp_path)
    _stub(tmp_path, "one.py")
    steps = (_traced(tmp_path, "reader", reads=("x",)),
             _traced(tmp_path, "writer", writes=("x",)))
    with pytest.raises(StepOrderError, match="'reader'"):
        copper_stage1.run_steps(steps, str(tmp_path / "d"), external=())
    assert not (tmp_path / "trace.txt").exists()


def test_the_hook_refuses_an_unregistered_gross_baci_version_by_step_name(
        calls, tmp_path):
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


# ---------------------------------------------------------------------------
# The feed drivers' one body
# ---------------------------------------------------------------------------

def test_a_feed_driver_takes_its_description_from_the_table():
    step = {s.name: s for s in copper_stage1.STEPS}["icsg_feed"]
    assert step.spec is copper_stage1.ICSG_SPEC and step.how is Kind.FEED
    text = copper_stage1.driver_description(step)
    assert "config/config.yaml" in text and "another BACI feed run" in text
    assert "build_trade_shares" in text


def test_drive_takes_the_lock_named_after_the_step(monkeypatch, tmp_path):
    seen = {}
    from contextlib import contextmanager

    @contextmanager
    def lock(name, *a, **kw):
        seen["lock"] = name
        yield

    monkeypatch.setattr(copper_stage1, "stage_lock", lock)
    monkeypatch.setattr(copper_stage1, "start_run_log", lambda *a: seen.update(log=a))
    monkeypatch.setattr(copper_stage1, "run_feed",
                        lambda spec, acc_id: seen.update(feed=spec.feed_id, acc=acc_id))
    monkeypatch.setattr(sys, "argv", ["x"])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.yaml").write_text("pipeline:\n  acc_id: copper\n")
    for step in (s for s in copper_stage1.STEPS if s.how is Kind.FEED):
        copper_stage1.drive(step.spec)
        assert seen["lock"] == step.name and seen["feed"] == step.spec.feed_id
        assert seen["log"] == ("data", step.spec.feed_id)


def test_drive_help_exits_zero_and_builds_nothing(monkeypatch, tmp_path, capsys):
    def boom(*a, **kw):
        raise AssertionError("built or locked")

    monkeypatch.setattr(copper_stage1, "stage_lock", boom)
    monkeypatch.setattr(copper_stage1, "run_feed", boom)
    monkeypatch.setattr(sys, "argv", ["x", "--help"])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        copper_stage1.drive(copper_stage1.BACI_FEED)
    assert e.value.code == 0
    assert "config/config.yaml" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
