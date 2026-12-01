"""test_steps.py — the Step table and the DataLayout (#244).

The table of ``pysuto.steps`` is the one place that says which stage reads which run,
which takes knobs and where its run directory may live. The tests cross its interface:
the table's own invariants, the command line it generates (``add_arguments``) read back
from the command line it writes (``argv``), the knob protocol of a subcommand and the
paths of a ``DataLayout``. A run of the real stages is ``test_step_commands.py``.
"""
from __future__ import annotations

import dataclasses
import os

import pytest

from pysuto.__main__ import _parser, main
from pysuto.pipeline import STEPS, Chain
from pysuto.layout import DataLayout
from pysuto.steps import ALL_STEPS, STEP_TABLE, find_step


def _parse(argv):
    return _parser().parse_args(argv)


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

def test_the_stages_are_the_six_of_the_chain_in_order():
    assert ALL_STEPS == ("feed", "imp", "const", "opt", "uncprop", "psut")
    assert [s.name for s in STEP_TABLE] == list(ALL_STEPS)


def test_every_upstream_is_an_earlier_stage_and_only_the_first_stage_has_none():
    for i, s in enumerate(STEP_TABLE):
        if i == 0:
            assert s.upstream is None
        else:
            assert s.upstream in ALL_STEPS[:i], s.name


def test_the_chain_has_one_field_per_stage_the_table_names():
    names = [f.name for f in dataclasses.fields(Chain)]
    assert names == ["feed_run_ids"] + list(ALL_STEPS[1:])


def test_every_stage_but_the_first_has_knobs_and_a_sweep_varies_stages_2_to_4():
    assert tuple(s.name for s in STEP_TABLE if s.knobs) == ALL_STEPS[1:]
    assert STEPS == ("imp", "const", "opt")


@pytest.mark.parametrize("step", STEP_TABLE, ids=lambda s: s.name)
def test_a_step_has_knobs_exactly_when_the_case_resolves_a_knob_set_for_it(step):
    from pysuto.tutorial import toy
    if step.knobs:
        assert toy.CASE.knobs_for(step.name).knobs()
    else:
        with pytest.raises(KeyError, match="no knobs"):
            toy.CASE.knobs_for(step.name)


@pytest.mark.parametrize("name, dirs", [
    ("feed", ()), ("imp", ("imp",)), ("const", ("imp", "const")), ("opt", ("const",)),
    ("uncprop", ()), ("psut", ())])
def test_the_run_directories_a_step_takes_follow_from_its_upstream_and_itself(name, dirs):
    assert find_step(name).dirs() == dirs


def test_an_unknown_step_is_refused_listing_the_stages():
    with pytest.raises(KeyError, match="unknown step 'nope'.*feed, imp"):
        find_step("nope")


def test_the_chain_names_the_runs_a_step_reads():
    chain = Chain(feed_run_ids=("f1", "f2"), imp="i", const="c", opt="o")
    assert chain.upstream_of("imp") == ("f1", "f2")
    assert [chain.upstream_of(s) for s in ("const", "opt", "uncprop", "psut")] == \
        ["i", "c", "o", "o"]


# ---------------------------------------------------------------------------
# The command line: what argv writes, add_arguments reads
# ---------------------------------------------------------------------------

def test_a_step_reads_back_the_command_line_the_pipeline_writes_for_it():
    knobs = {"TOL_GAP_REL": 1e-6, "QP_VARIABLES": "flows"}
    argv = find_step("opt").argv("toy", "/d", "a label", "const_1", dirs={"const": "/c"},
                            knobs=knobs)
    args = _parse(argv)
    assert (args.command, args.case, args.data_dir, args.label) == ("opt", "toy", "/d",
                                                                    "a label")
    assert (args.upstream, args.const_dir) == ("const_1", "/c")
    assert args.knob_overrides == ["TOL_GAP_REL=1e-06", "QP_VARIABLES='flows'"]


def test_imp_takes_every_feed_run_and_its_directory_and_config():
    argv = find_step("imp").argv("toy", "/d", "l", ("f1", "f2"), config="c.yaml",
                            dirs={"imp": "/i", "const": "/ignored"})
    args = _parse(argv)
    assert (args.upstream, args.config, args.imp_dir) == (["f1", "f2"], "c.yaml", "/i")
    assert not hasattr(args, "const_dir")


def test_a_step_without_a_flag_gets_none_of_it_on_its_command_line():
    argv = find_step("uncprop").argv("toy", "/d", "l", "opt_1", config="c.yaml",
                                dirs={"imp": "/i"})
    assert argv == ["uncprop", "--case=toy", "--data-dir=/d", "--label=l",
                    "--opt-run-id=opt_1"]


def test_the_feed_step_reads_no_run():
    args = _parse(find_step("feed").argv("toy", "/d", "l", None))
    assert args.command == "feed" and not hasattr(args, "upstream")


@pytest.mark.parametrize("name", ["imp", "const", "opt", "uncprop", "psut"])
def test_the_steps_with_knobs_take_set_and_the_feed_step_refuses_it(name):
    assert "--set=X=1" in find_step(name).argv("toy", "/d", "l", "up", knobs={"X": 1})
    with pytest.raises(SystemExit) as exc:
        _parse(["feed", "--case", "toy", "--data-dir", "d", "--set", "X=1"])
    assert exc.value.code == 2


def test_the_psut_flags_and_the_prior_mode_default():
    args = _parse(["psut", "--case", "toy", "--data-dir", "d", "--opt-run-id", "o",
                   "--primary", "CC", "--timesteps", "2020", "2021", "--sankey", "2020",
                   "--no-png", "--figs-dir", "f"])
    assert (args.primary, args.timesteps, args.sankey, args.png, args.figs_dir) == \
        ("CC", ["2020", "2021"], ["2020"], False, "f")
    bare = _parse(["psut", "--case", "toy", "--data-dir", "d", "--opt-run-id", "o",
                   "--sankey"])
    assert bare.sankey == [] and bare.png is True and bare.primary is None
    assert _parse(["opt", "--case", "toy", "--data-dir", "d",
                   "--const-run-id", "c"]).prior_mode == "cold"


@pytest.mark.parametrize("argv, message", [
    (["opt", "--data-dir", "d", "--const-run-id", "c"], "--case is required"),
    (["opt", "--case", "nope", "--data-dir", "d", "--const-run-id", "c"],
     "unknown case 'nope'"),
    (["opt", "--case", "toy", "--data-dir", "d", "--const-run-id", "c",
      "--set", "NOT_A_KNOB=1"], "is not a knob"),
    (["opt", "--case", "toy", "--data-dir", "d", "--const-run-id", "c",
      "--set", "TOL_GAP_REL='x'"], "expected float"),
    (["imp", "--case", "toy", "--data-dir", "d", "--feed-run-id", "f",
      "--set", "TIME_WINDOW=1.5"], "expected int"),
    (["const", "--case", "toy", "--data-dir", "d", "--imp-run-id", "i",
      "--set", "P_PROP='x'"], "expected float"),
])
def test_a_bad_case_or_knob_ends_the_command_with_a_usage_error(argv, message, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    err = capsys.readouterr().err
    assert exc.value.code == 2 and message in err and "Traceback" not in err


def test_a_step_without_its_upstream_run_is_refused(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["opt", "--case", "toy", "--data-dir", "d"])
    assert exc.value.code == 2 and "--const-run-id" in capsys.readouterr().err


def test_the_diagnostic_commands_require_their_run_id(capsys):
    for command in ("solver-stats", "solve-diag", "uncprop-diag"):
        with pytest.raises(SystemExit) as exc:
            main([command, "--data-dir", "d"])
        assert exc.value.code == 2, command


# ---------------------------------------------------------------------------
# Running a step: knobs reach the stage function, a lock is taken
# ---------------------------------------------------------------------------

def test_a_step_hands_its_parsed_knobs_and_options_to_the_stage_function(
        tmp_path, monkeypatch):
    from pysuto import steps
    seen = {}
    monkeypatch.setattr(steps, "start_run_log", lambda *a: None)
    monkeypatch.setattr("pysuto.stages.run_opt", lambda case, up, label, **kw:
                        seen.update(up=up, label=label, kw=kw) or "opt_x")
    assert main(["opt", "--case", "toy", "--data-dir", str(tmp_path), "--const-run-id",
                 "const_1", "--const-dir", "c", "--prior-mode", "warm",
                 "--set", "TOL_GAP_REL=1e-6", "--set", "QP_VARIABLES='flows'",
                 "--run-id-file", str(tmp_path / "rid")]) == 0
    assert seen["up"] == "const_1" and seen["label"] == "toy"          # label: the case id
    assert seen["kw"] == {"data_dir": str(tmp_path), "const_dir": "c",
                          "prior_mode": "warm",
                          "overrides": {"TOL_GAP_REL": 1e-6, "QP_VARIABLES": "flows"}}
    assert (tmp_path / "rid").read_text() == "opt_x\n"


def test_a_section_knob_reaches_the_stage_as_an_override(tmp_path, monkeypatch):
    from pysuto import steps
    seen = {}
    monkeypatch.setattr(steps, "start_run_log", lambda *a: None)
    monkeypatch.setattr("pysuto.stages.run_imp", lambda case, up, label, **kw:
                        seen.update(case=case, up=up, kw=kw) or "imp_x")
    main(["imp", "--case", "toy", "--data-dir", str(tmp_path), "--feed-run-id", "f1",
          "--feed-run-id", "f2", "--set", "TIME_WINDOW=5"])
    assert seen["up"] == ["f1", "f2"]
    assert seen["kw"]["overrides"] == {"TIME_WINDOW": 5}
    assert seen["case"].imp.TIME_WINDOW == 3        # the stage function applies it


@pytest.mark.parametrize("name, args", [
    ("imp", ["--feed-run-id", "f"]), ("const", ["--imp-run-id", "i"]),
    ("opt", ["--const-run-id", "c"]), ("uncprop", ["--opt-run-id", "o"]),
    ("psut", ["--opt-run-id", "o"])])
def test_a_step_refuses_to_start_while_the_data_dir_s_lock_is_held(
        name, args, tmp_path, monkeypatch):
    from pysuto import steps
    from pysuto.registry import LockHeld, stage_lock
    monkeypatch.setattr(steps, "start_run_log", lambda *a: None)
    with stage_lock("held_by_test", root=str(tmp_path / "proc")):
        with pytest.raises(LockHeld, match="held_by_test"):
            main([name, "--case", "toy", "--data-dir", str(tmp_path), *args])


def test_the_feed_step_lets_the_builders_its_hook_starts_join_its_lock(
        tmp_path, monkeypatch):
    """A Stage 1 hook (copper's) starts builder scripts that take the stage lock; run as a
    subcommand by hand, the feed step holds the lock and its children join that hold."""
    import subprocess
    import sys
    from pysuto import steps
    from pysuto.registry.lock import HOLDER_ENV
    monkeypatch.delenv(HOLDER_ENV, raising=False)       # not inside another holder
    monkeypatch.setattr(steps, "start_run_log", lambda *a: None)
    proc = str(tmp_path / "proc")
    child = ("import sys; from pysuto.registry import stage_lock\n"
             "with stage_lock('build_trade_shares', root=sys.argv[1]): pass\n")

    def hook(case, up, label, **kw):
        done = subprocess.run([sys.executable, "-c", child, proc],
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return "feed_x"

    monkeypatch.setattr("pysuto.stages.run_feed", hook)
    assert main(["feed", "--case", "toy", "--data-dir", str(tmp_path)]) == 0


# ---------------------------------------------------------------------------
# The data layout
# ---------------------------------------------------------------------------

def test_the_data_layout_names_every_path_of_the_data_dir_once():
    layout = DataLayout("d")
    assert layout.proc == os.path.join("d", "proc")
    assert layout.input == os.path.join("d", "input")
    assert layout.logs == os.path.join("d", "logs")
    assert layout.feed_registry == os.path.join("d", "proc", "feed", "registry")
    assert layout.stage_dir("opt") == os.path.join("d", "proc", "opt")
