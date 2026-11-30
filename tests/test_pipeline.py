"""test_pipeline.py — pysuto.pipeline: Pipeline and Chain (#103), Axis and Sweep (#105).

The child process of a step is replaced by one fake, monkeypatched over
``Pipeline._launch``, that parses the step's command line with the real parser of
``python -m pysuto`` (case reference, upstream run id(s), label, directories,
``KNOB=repr`` knobs) and writes a sidecar into a fake ``data/proc``; the case is a stub,
so no real stage runs. Setting ``FAKE_FAIL=<stage>`` makes that stage
raise ``StepFailed``; ``FAKE_FAIL_SET=<pair>`` does the same for any stage given that
knob (``KNOB=repr(value)``). Like a real child, the fake one writes its run under
``imp_dir`` / ``const_dir`` when given, and fails when its upstream run is not in the
directory it was told to read. ``test_pysuto_run.py`` runs real children.
"""
from __future__ import annotations

import dataclasses
from dataclasses import asdict
import json
import math
import os
import site
import subprocess
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from pysuto.pipeline import (GIT_LOCATION_VARS, STEPS, Axis, Chain, Pipeline, StepFailed,
                             Sweep, default_scratch_dir)
from pysuto.registry import SweepRunRegistry


class StubCase:
    """The part of a ``CaseSpec`` the pipeline touches."""
    id, acc_id, stage1 = "stub", "stub", None


def resolve(reference):
    return StubCase()


@dataclasses.dataclass
class FakeSpec:
    """What the fake child reads from its command line."""
    step: str
    case: str
    label: str
    upstream: object
    data_dir: str
    config: object
    dirs: dict
    knobs: list
    log_path: str


def _fake_spec(argv, log_path) -> FakeSpec:
    from pysuto.__main__ import _parser
    args = _parser().parse_args(argv)
    dirs = {f"{s}_dir": getattr(args, f"{s}_dir") for s in ("imp", "const")
            if getattr(args, f"{s}_dir", None) is not None}
    return FakeSpec(step=args.command, case=args.case, label=args.label,
                    upstream=getattr(args, "upstream", None), data_dir=args.data_dir,
                    config=getattr(args, "config", None), dirs=dirs,
                    knobs=list(getattr(args, "knob_overrides", [])), log_path=log_path)


def _fake_launch(self, argv, log_path):
    spec = _fake_spec(argv, log_path)
    step = spec.step
    stage = step
    sets = spec.knobs
    print(f"{stage} starting", flush=True)
    if os.environ.get("FAKE_FAIL") == stage or os.environ.get("FAKE_FAIL_SET") in sets:
        raise StepFailed(step, 3, f"{stage} starting\nboom", spec.log_path)
    data_dir = spec.data_dir
    proc = os.path.join(data_dir, "proc")
    upstream, dirs = spec.upstream, spec.dirs
    read = {"const": (upstream, dirs.get("imp_dir")),
            "opt": (upstream, dirs.get("const_dir"))}.get(stage)
    if read:
        where = read[1] or os.path.join(proc, {"const": "imp", "opt": "const"}[stage])
        if not os.path.isdir(os.path.join(where, read[0])):
            raise StepFailed(step, 4, f"no upstream run {read[0]} in {where}",
                             spec.log_path)
    rid = f"{stage}_20261021_120000_{uuid.uuid4().hex[:8]}"
    up = {"imp": {"feed_run_ids": upstream}, "const": {"imp_run_id": upstream},
          "opt": {"const_run_id": upstream}}[stage]
    out = {"imp": dirs.get("imp_dir"), "const": dirs.get("const_dir"),
           "opt": None}[stage] or os.path.join(proc, stage)
    d = os.path.join(out, rid)
    os.makedirs(d)
    with open(os.path.join(d, "metadata.json"), "w") as f:
        json.dump({"run_id": rid, "label": spec.label, "parents": {"upstream": up},
                   "stage_config": {"sets": sets, "spec": asdict(spec)}}, f)
    return rid


@pytest.fixture(autouse=True)
def _fake_children(monkeypatch):
    monkeypatch.setattr(Pipeline, "_launch", _fake_launch)
    monkeypatch.setattr("pysuto.pipeline.resolve_case", resolve)


FEEDS = ("feed_icsg_1", "feed_baci_2")


def _sidecar(repo, stage, rid):
    path = repo.root / "data" / "proc" / stage / rid / "metadata.json"
    return json.loads(path.read_text())


def _write_run(root, stage, upstream):
    rid = f"{stage}_20261020_000000_{uuid.uuid4().hex[:8]}"
    d = root / "data" / "proc" / stage / rid
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({"run_id": rid,
                                                 "parents": {"upstream": upstream}}))
    return rid


@pytest.fixture
def repo(tmp_path):
    """A fake checkout: a scripts/ directory (git tracks it) and a base chain."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "keep.py").write_text("")
    imp   = _write_run(tmp_path, "imp", {"feed_run_ids": list(FEEDS)})
    const = _write_run(tmp_path, "const", {"imp_run_id": imp})
    opt   = _write_run(tmp_path, "opt", {"const_run_id": const})
    return SimpleNamespace(root=tmp_path,
                           base=Chain(feed_run_ids=FEEDS, imp=imp, const=const, opt=opt))


def _pipeline(repo, steps=STEPS, run_dirs=None):
    return Pipeline(steps=steps, base=repo.base, cwd=str(repo.root),
                    log_dir=str(repo.root / "logs"), run_dirs=run_dirs, case="stub")


class TestChain:

    def test_from_opt_run_resolves_const_imp_and_feeds_through_the_sidecars(self, repo):
        got = Chain.from_opt_run(repo.base.opt, root=str(repo.root / "data" / "proc"))
        assert got == repo.base


class TestPipelineRun:

    def test_a_three_step_chain_threads_each_new_run_id_into_the_next_step(self, repo):
        chain = _pipeline(repo).run({}, label="t1")
        assert chain.feed_run_ids == FEEDS
        assert len({chain.imp, chain.const, chain.opt} & {repo.base.imp, repo.base.const,
                                                          repo.base.opt}) == 0
        up = lambda s, r: _sidecar(repo, s, r)["parents"]["upstream"]
        assert up("imp", chain.imp) == {"feed_run_ids": list(FEEDS)}
        assert up("const", chain.const) == {"imp_run_id": chain.imp}
        assert up("opt", chain.opt) == {"const_run_id": chain.const}
        assert _sidecar(repo, "const", chain.const)["label"] == "t1"

    def test_an_override_reaches_its_stage_only_as_a_repr(self, repo):
        chain = _pipeline(repo).run({"const.ANCHOR_CV": 0.02, "imp.TIME_METHOD": "linear",
                                     "opt.TIMESTEPS": ["1995"]}, label="t2")
        sets = lambda s, r: _sidecar(repo, s, r)["stage_config"]["sets"]
        assert sets("imp", chain.imp) == ["TIME_METHOD='linear'"]
        assert sets("const", chain.const) == ["ANCHOR_CV=0.02"]
        assert sets("opt", chain.opt) == ["TIMESTEPS=['1995']"]

    def test_a_later_slice_starts_from_the_base_chains_upstream_run(self, repo):
        chain = _pipeline(repo, steps=("const", "opt")).run({}, label="t3")
        assert chain.imp == repo.base.imp
        assert _sidecar(repo, "const", chain.const)["parents"]["upstream"] == {
            "imp_run_id": repo.base.imp}

    def test_a_prefix_slice_leaves_no_stale_later_run_in_the_chain(self, repo):
        chain = _pipeline(repo, steps=("imp", "const")).run({}, label="t5")
        assert chain.const is not None and chain.const != repo.base.const
        assert chain.opt is None

    def test_a_failing_step_raises_with_its_output_tail_and_runs_nothing_after(
            self, repo, monkeypatch):
        monkeypatch.setenv("FAKE_FAIL", "const")
        with pytest.raises(StepFailed, match="boom") as exc:
            _pipeline(repo).run({}, label="t4")
        assert exc.value.step == "const" and exc.value.returncode == 3
        assert "const starting" in exc.value.tail
        assert len(_runs(repo, "opt")) == 1                       # the base only


class TestPipelineDataDir:

    def test_a_sweep_writes_under_its_pipelines_data_dir_and_nowhere_else(self, repo):
        elsewhere = repo.root / "elsewhere"
        for stage, rid in (("imp", repo.base.imp), ("const", repo.base.const),
                           ("opt", repo.base.opt)):
            d = elsewhere / "proc" / stage
            d.mkdir(parents=True)
            (repo.root / "data" / "proc" / stage / rid).rename(d / rid)
        before = {p for p in repo.root.rglob("*") if "elsewhere" not in p.parts}
        pipeline = Pipeline(steps=STEPS, base=repo.base, cwd=str(repo.root),
                            case="stub", data_dir=str(elsewhere))
        sweep = Sweep(pipeline, [Axis("imp.TIME_WINDOW", [2, 3])], mode="grid")
        sid = sweep.run(label="dd")
        assert (elsewhere / "proc" / "sweep" / sid).is_dir()
        assert len(list((elsewhere / "proc" / "opt").iterdir())) == 3   # base + 2 points
        assert (elsewhere / "logs" / "pipeline").is_dir()
        assert {p for p in repo.root.rglob("*") if "elsewhere" not in p.parts} == before


class TestPipelineRunDirs:

    def test_a_step_with_a_run_dir_writes_there_and_the_next_step_reads_it_there(
            self, repo, tmp_path_factory):
        scratch = tmp_path_factory.mktemp("scratch")
        dirs = {"imp": str(scratch / "imp"), "const": str(scratch / "const")}
        chain = _pipeline(repo, run_dirs=dirs).run({}, label="elsewhere")
        assert (scratch / "imp" / chain.imp).is_dir()
        assert (scratch / "const" / chain.const).is_dir()
        assert (repo.root / "data" / "proc" / "opt" / chain.opt).is_dir()
        assert len(_runs(repo, "imp")) == 1 and len(_runs(repo, "const")) == 1

    def test_a_step_reads_a_base_run_from_data_proc_whatever_its_stages_run_dir(
            self, repo, tmp_path_factory):
        """An opt-only pipeline's upstream is the base const, which lives in data/proc."""
        scratch = tmp_path_factory.mktemp("scratch")
        chain = _pipeline(repo, steps=("const", "opt"),
                          run_dirs={"const": str(scratch / "const")}).run({}, label="b")
        assert chain.imp == repo.base.imp and (scratch / "const" / chain.const).is_dir()

    @pytest.mark.parametrize("dirs", [{"opt": "x"}, {"imp": "x"}])
    def test_run_dirs_name_only_imp_or_const_steps_of_the_pipeline(self, repo, dirs):
        with pytest.raises(ValueError, match="run_dirs"):
            _pipeline(repo, steps=("const", "opt"), run_dirs=dirs)


class TestLaunch:
    """The real ``_launch`` with a fake child: ``subprocess.run`` stands in."""

    def _launch_with(self, repo, monkeypatch, write):
        import subprocess as sp
        import pysuto.pipeline as pl
        monkeypatch.undo()          # the autouse fake of _launch is not wanted here
        monkeypatch.setattr(pl, "resolve_case", resolve)

        def run(cmd, **kw):
            write(cmd[-1].split("=", 1)[1])        # --run-id-file=<path>
            return sp.CompletedProcess(cmd, 0)

        monkeypatch.setattr(pl.subprocess, "run", run)
        pipe = _pipeline(repo, steps=("opt",))
        return pipe.run({}, label="launch")

    def test_a_child_that_exits_0_without_a_run_id_file_raises_step_failed(
            self, repo, monkeypatch):
        with pytest.raises(StepFailed, match="wrote no run id") as exc:
            self._launch_with(repo, monkeypatch, lambda path: None)
        assert exc.value.step == "opt" and exc.value.returncode == 0

    def test_a_child_that_writes_a_blank_run_id_raises_step_failed(
            self, repo, monkeypatch):
        def blank(path):
            open(path, "w").write("\n")
        with pytest.raises(StepFailed, match="wrote no run id"):
            self._launch_with(repo, monkeypatch, blank)

    def test_a_child_that_writes_a_run_id_returns_it(self, repo, monkeypatch):
        def good(path):
            open(path, "w").write("opt_x\n")
        assert self._launch_with(repo, monkeypatch, good).opt == "opt_x"


class TestPipelineRelativePaths:

    def test_a_relative_config_and_run_dir_resolve_against_the_pipelines_cwd(
            self, repo, monkeypatch, tmp_path_factory):
        """The drivers once ran with ``cwd=cwd``; a path is relative to it, not to the
        process's working directory (#186 review)."""
        elsewhere = tmp_path_factory.mktemp("process_cwd")
        monkeypatch.chdir(elsewhere)
        chain = Pipeline(steps=("imp", "const"), base=repo.base, cwd=str(repo.root),
                         case="stub", config="c.yaml",
                         run_dirs={"imp": "scratch/imp", "const": "scratch/const"},
                         log_dir=str(repo.root / "logs")).run({}, label="rel")
        side = _sidecar_in(repo.root / "scratch" / "const", chain.const)
        spec = side["stage_config"]["spec"]
        assert spec["config"] == str(repo.root / "c.yaml")
        assert spec["dirs"] == {"imp_dir": str(repo.root / "scratch" / "imp"),
                                "const_dir": str(repo.root / "scratch" / "const")}
        assert not (elsewhere / "scratch").exists()

    def test_the_case_is_resolved_once_to_validate_it_and_travels_as_its_reference(
            self, repo, monkeypatch):
        calls = []
        monkeypatch.setattr("pysuto.pipeline.resolve_case",
                            lambda ref: calls.append(ref) or StubCase())
        Pipeline(steps=("opt",), base=repo.base, cwd=str(repo.root), case="some.ref")
        assert calls == ["some.ref"]
        chain = _pipeline(repo, steps=("opt",)).run({}, label="ref")
        assert _sidecar(repo, "opt", chain.opt)["stage_config"]["spec"]["case"] == "stub"


def _sidecar_in(root, rid):
    return json.loads((root / rid / "metadata.json").read_text())


class TestPipelineRefusals:

    def test_steps_must_be_a_contiguous_slice_of_the_stages(self, repo):
        with pytest.raises(ValueError, match="contiguous"):
            _pipeline(repo, steps=("imp", "opt"))

    def test_a_key_of_an_unknown_stage_or_a_stage_outside_the_steps_is_refused(self, repo):
        with pytest.raises(KeyError, match="feed"):
            _pipeline(repo).run({"feed.P_PROP": 1.5, "const.P_PROP": 1.5}, label="x")
        with pytest.raises(KeyError, match="imp.Q_REG"):
            _pipeline(repo, steps=("const", "opt")).run({"imp.Q_REG": 2.0}, label="x")
        with pytest.raises(KeyError, match="no stage"):
            _pipeline(repo).run({"P_PROP": 1.5}, label="x")

    def test_a_tied_knob_set_on_one_side_only_or_to_two_values_is_refused(self, repo):
        p = _pipeline(repo)
        with pytest.raises(ValueError, match="imp.P_PROP.*const.P_PROP"):
            p.run({"imp.P_PROP": 1.5}, label="x")
        with pytest.raises(ValueError, match="share one value"):
            p.run({"imp.P_PROP": 1.5, "const.P_PROP": 1.4}, label="x")

    def test_a_tie_with_one_side_outside_the_steps_is_not_split(self, repo):
        chain = _pipeline(repo, steps=("const", "opt")).run({"const.P_PROP": 1.5},
                                                           label="x")
        assert _sidecar(repo, "const", chain.const)["stage_config"]["sets"] == [
            "P_PROP=1.5"]

    def test_nothing_runs_when_an_override_is_refused(self, repo):
        with pytest.raises(ValueError):
            _pipeline(repo).run({"imp.P_PROP": 1.5}, label="x")
        assert len(list((repo.root / "data" / "proc" / "imp").iterdir())) == 1


# =============================================================================
# Axis and Sweep (#105)
# =============================================================================

class TestAxis:

    def test_a_linear_interval_maps_the_unit_interval_onto_lo_hi(self):
        ax = Axis.interval("const.ANCHOR_CV", 0.005, 0.02)
        assert ax.keys == ("const.ANCHOR_CV",)
        got = [ax.sample(u) for u in (0.0, 0.5, 1.0)]
        assert got == pytest.approx([0.005, 0.0125, 0.02], rel=1e-12)

    def test_a_log_interval_puts_the_geometric_mean_at_the_middle(self):
        ax = Axis.interval("const.SIGMA_C_ABS_FLOOR", 1e-6, 1e-3, log=True)
        got = [ax.sample(u) for u in (0.0, 0.5, 1.0)]
        assert got == pytest.approx([1e-6, math.sqrt(1e-9), 1e-3], rel=1e-10)
        assert all(type(v) is float for v in got)

    def test_a_list_axis_splits_the_unit_interval_into_equal_bins(self):
        ax = Axis("imp.TIME_WINDOW", [2, 3, 5])
        assert [ax.sample(u) for u in (0.0, 0.33, 0.34, 0.66, 0.67, 0.999, 1.0)] == \
            [2, 2, 3, 3, 5, 5, 5]

    def test_an_axis_needs_a_non_empty_list_or_a_distribution(self):
        with pytest.raises(ValueError):
            Axis("imp.Q_REG", [])
        with pytest.raises(TypeError):
            Axis("imp.Q_REG", 3.0)


class TestSweepPoints:

    def test_random_points_are_reproducible_from_the_seed(self, repo):
        axes = [Axis.interval("const.ANCHOR_CV", 0.005, 0.02),
                Axis("imp.TIME_WINDOW", [2, 3])]
        a = Sweep(_pipeline(repo), axes, n_points=8, seed=7).points()
        b = Sweep(_pipeline(repo), axes, n_points=8, seed=7).points()
        c = Sweep(_pipeline(repo), axes, n_points=8, seed=8).points()
        assert a == b and a != c and len(a) == 8
        assert all(0.005 <= p["const.ANCHOR_CV"] <= 0.02 for p in a)

    def test_the_hypercube_gives_every_list_level_the_same_number_of_points(self, repo):
        sweep = Sweep(_pipeline(repo), [Axis("imp.TIME_WINDOW", [2, 3, 5]),
                                        Axis.interval("const.ANCHOR_CV", 0.005, 0.02)],
                      n_points=12, seed=1)
        assert Counter(p["imp.TIME_WINDOW"] for p in sweep.points()) == {2: 4, 3: 4, 5: 4}

    def test_a_tied_axis_fans_one_value_to_every_key(self, repo):
        tied = Axis.interval(("imp.P_PROP", "const.P_PROP"), 1.1, 1.5)
        pts = Sweep(_pipeline(repo), [tied], n_points=4, seed=0).points()
        assert all(p["imp.P_PROP"] == p["const.P_PROP"] for p in pts)

    def test_a_grid_runs_every_combination(self, repo):
        sweep = Sweep(_pipeline(repo), [Axis("imp.TIME_WINDOW", [2, 3, 5]),
                                        Axis("const.STOCK_BOUNDS_MODE", ["soft", "hard"])],
                      mode="grid")
        got = {(p["imp.TIME_WINDOW"], p["const.STOCK_BOUNDS_MODE"]) for p in sweep.points()}
        assert got == {(w, m) for w in (2, 3, 5) for m in ("soft", "hard")}

    def test_sweep_points_skip_the_feasibility_probe_unless_told_otherwise(self, repo):
        ax = [Axis("const.ANCHOR_CV", [0.01, 0.02])]
        assert all(p["opt.FEASIBILITY_CHECK"] == "none"
                   for p in Sweep(_pipeline(repo), ax, mode="grid").points())
        fixed = Sweep(_pipeline(repo), ax, mode="grid",
                      fixed={"opt.FEASIBILITY_CHECK": "first"})
        assert all(p["opt.FEASIBILITY_CHECK"] == "first" for p in fixed.points())
        no_opt = Sweep(_pipeline(repo, steps=("imp", "const")), ax, mode="grid")
        assert all("opt.FEASIBILITY_CHECK" not in p for p in no_opt.points())

    @pytest.mark.parametrize("kw,err", [
        ({"mode": "grid", "n_points": 4}, ValueError),
        ({"mode": "grid", "seed": 1}, ValueError),
        ({"mode": "random", "seed": 1}, ValueError),
        ({"mode": "random", "n_points": 4}, ValueError),
        ({"mode": "lhs", "n_points": 4, "seed": 1}, ValueError),
    ])
    def test_each_mode_takes_only_its_own_arguments(self, repo, kw, err):
        with pytest.raises(err):
            Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.01, 0.02])], **kw)

    def test_a_grid_refuses_a_distribution_axis(self, repo):
        with pytest.raises(ValueError, match="grid"):
            Sweep(_pipeline(repo), [Axis.interval("const.ANCHOR_CV", 0.005, 0.02)],
                  mode="grid")

    def test_bad_keys_are_refused_when_the_sweep_is_declared(self, repo):
        with pytest.raises(KeyError):
            Sweep(_pipeline(repo, steps=("const", "opt")), [Axis("imp.Q_REG", [2.0])],
                  mode="grid")
        with pytest.raises(ValueError, match="share one value|set together"):
            Sweep(_pipeline(repo), [Axis("imp.P_PROP", [1.2, 1.4]),
                                    Axis("const.P_PROP", [1.2, 1.4])], mode="grid")
        with pytest.raises(ValueError, match="more than one axis"):
            Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.01]),
                                    Axis("const.ANCHOR_CV", [0.02])], mode="grid")


class TestSweepPlan:

    def test_a_sweep_over_a_later_step_plans_one_run_of_each_earlier_step(self, repo):
        sweep = Sweep(_pipeline(repo), [Axis("opt.TOL_GAP_REL", [1e-6, 1e-7, 1e-8])],
                      mode="grid")
        assert sweep.plan() == {"imp": 1, "const": 1, "opt": 3}

    def test_a_sweep_over_an_early_step_plans_every_later_step_per_point(self, repo):
        sweep = Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.01, 0.02]),
                                        Axis("opt.TOL_GAP_REL", [1e-6, 1e-8])], mode="grid")
        assert sweep.plan() == {"imp": 1, "const": 2, "opt": 4}

    def test_the_disk_need_follows_the_plan(self, repo, monkeypatch):
        """Three solver-only points write one imp, one const and three opt runs:
        0.08 + 0.85 + 3 × 0.08 + 3 GB reserve = 4.17 GB."""
        import pysuto.pipeline as pl
        sweep = Sweep(_pipeline(repo), [Axis("opt.TOL_GAP_REL", [1e-6, 1e-7, 1e-8])],
                      mode="grid")
        assert sweep.disk_need_gb() == pytest.approx(4.17, rel=1e-9)
        monkeypatch.setattr(pl.shutil, "disk_usage",
                            lambda _p: SimpleNamespace(total=0, used=0,
                                                       free=4.2 * 1024 ** 3))
        assert sweep.run("fits")

    def test_a_sweep_that_keeps_only_its_last_step_counts_only_those_runs_on_disk(
            self, repo, tmp_path_factory):
        """Two const points: 2 × 0.08 GB of opt runs + 3 GB reserve; imp and const go to
        the scratch store."""
        sweep = Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.01, 0.02])], mode="grid",
                      keep_intermediate=False,
                      scratch_dir=str(tmp_path_factory.mktemp("shm")))
        assert sweep.disk_need_gb() == pytest.approx(3.16, rel=1e-9)
        assert sweep.declaration()["keep_intermediate"] is False


def _runs(repo, stage):
    return sorted(p.name for p in (repo.root / "data" / "proc" / stage).iterdir())


def _sweeps(repo):
    return SweepRunRegistry(str(repo.root / "data" / "proc" / "sweep"))


def _one_point_sweep(repo):
    return Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.01])], mode="grid")


def _git(repo, *args, cwd=None):
    """git in the fake checkout, never in the repository running the tests: a
    pre-commit hook exports GIT_DIR / GIT_INDEX_FILE, and an inherited one would
    point these commands at the real index."""
    env = {k: v for k, v in os.environ.items() if k not in GIT_LOCATION_VARS}
    return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
                          cwd=cwd or repo.root, check=True, capture_output=True,
                          text=True, env=env).stdout.strip()


class TestSweepRun:

    def test_points_run_in_order_and_a_failed_point_does_not_stop_the_sweep(
            self, repo, monkeypatch):
        monkeypatch.setenv("FAKE_FAIL_SET", "ANCHOR_CV=0.02")
        sweep = Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.01, 0.02, 0.03])],
                      mode="grid")
        sid = sweep.run(label="s1")
        reg = SweepRunRegistry(str(repo.root / "data" / "proc" / "sweep"))
        pts = reg.load_manifest(sid)["points"]
        assert [p["status"] for p in pts] == ["done", "failed", "done"]
        assert "boom" in pts[1]["error"] and pts[1]["runs"]["opt"] is None
        assert pts[0]["overrides"] == {"const.ANCHOR_CV": 0.01,
                                       "opt.FEASIBILITY_CHECK": "none"}
        assert _sidecar(repo, "const", pts[2]["runs"]["const"])["label"] == f"{sid} p002"
        side = reg.load_sidecar(sid)
        summary = side["stage_summary"]
        assert summary["n_done"] == 2 and summary["n_failed"] == 1
        assert side["parents"]["upstream"]["opt_run_id"] == repo.base.opt
        assert side["stage_config"]["mode"] == "grid"

    def test_a_point_that_changes_only_a_later_step_reuses_the_earlier_runs(self, repo):
        sid = Sweep(_pipeline(repo), [Axis("opt.TOL_GAP_REL", [1e-6, 1e-8])],
                    mode="grid").run(label="s2")
        pts = _sweeps(repo).load_manifest(sid)["points"]
        assert pts[0]["runs"]["const"] == pts[1]["runs"]["const"]
        assert pts[0]["runs"]["opt"] != pts[1]["runs"]["opt"]
        assert len(_runs(repo, "const")) == 2 and len(_runs(repo, "opt")) == 3

    def test_resume_reruns_only_the_points_not_done(self, repo, monkeypatch):
        monkeypatch.setenv("FAKE_FAIL_SET", "ANCHOR_CV=0.02")
        sweep = Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.01, 0.02])], mode="grid")
        sid = sweep.run(label="s3")
        n_opt = len(_runs(repo, "opt"))
        monkeypatch.delenv("FAKE_FAIL_SET")
        assert sweep.run(label="s3", resume=sid) == sid
        pts = _sweeps(repo).load_manifest(sid)["points"]
        assert [p["status"] for p in pts] == ["done", "done"]
        assert len(_runs(repo, "opt")) == n_opt + 1

    def test_resume_refuses_a_sweep_declared_differently(self, repo):
        sid = _one_point_sweep(repo).run("s4")
        other = Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.02])], mode="grid")
        with pytest.raises(ValueError, match="declared"):
            other.run("s4", resume=sid)

    def test_resume_refuses_another_base_chain(self, repo):
        sid = _one_point_sweep(repo).run("s7")
        other = dataclasses.replace(repo.base, opt=_write_run(
            repo.root, "opt", {"const_run_id": repo.base.const}))
        p = Pipeline(base=other, cwd=str(repo.root), log_dir=str(repo.root / "logs"),
                     case="stub")
        with pytest.raises(ValueError, match="declared"):
            Sweep(p, [Axis("const.ANCHOR_CV", [0.01])], mode="grid").run("s7", resume=sid)

    def test_resume_refuses_points_drawn_differently(self, repo, monkeypatch):
        """Same declaration, other points (a scipy upgrade can redraw a hypercube):
        the remaining points would not be the sweep's."""
        sweep = Sweep(_pipeline(repo), [Axis.interval("const.ANCHOR_CV", 0.005, 0.02)],
                      n_points=2, seed=3)
        sid = sweep.run("s8")
        sweep._points[1]["const.ANCHOR_CV"] = 0.0123
        reg = SweepRunRegistry(str(repo.root / "data" / "proc" / "sweep"))
        man = reg.load_manifest(sid)
        man["points"][1]["status"] = "pending"
        reg.update(sid, manifest=man)
        with pytest.raises(ValueError, match="drawn"):
            sweep.run("s8", resume=sid)

    def test_resume_refuses_a_manifest_from_another_commit(self, repo):
        _git(repo, "init", "-q")
        _git(repo, "add", "scripts")
        _git(repo, "commit", "-q", "-m", "one")
        sweep = Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.01])], mode="grid")
        sid = sweep.run("s5")
        (repo.root / "scripts" / "extra.py").write_text("")
        _git(repo, "add", "scripts")
        _git(repo, "commit", "-q", "-m", "two")
        with pytest.raises(RuntimeError, match="commit"):
            sweep.run("s5", resume=sid)

    def test_the_commit_is_the_checkouts_even_inside_a_git_hook(self, repo, monkeypatch,
                                                                tmp_path_factory):
        """A hook exports GIT_DIR / GIT_INDEX_FILE of the repository being committed;
        the sweep must read its own checkout and leave that other index alone."""
        _git(repo, "init", "-q")
        _git(repo, "add", "scripts")
        _git(repo, "commit", "-q", "-m", "one")
        other = tmp_path_factory.mktemp("other")
        _git(repo, "init", "-q", cwd=other)
        (other / "f.txt").write_text("x")
        _git(repo, "add", "f.txt", cwd=other)
        index = other / ".git" / "index"
        before = index.read_bytes()
        monkeypatch.setenv("GIT_DIR", str(other / ".git"))
        monkeypatch.setenv("GIT_INDEX_FILE", str(index))
        sid = _one_point_sweep(repo).run("h")
        side = _sweeps(repo).load_sidecar(sid)
        monkeypatch.delenv("GIT_DIR")
        monkeypatch.delenv("GIT_INDEX_FILE")
        assert side["stage_config"]["commit"] == _git(repo, "rev-parse", "HEAD")
        assert index.read_bytes() == before

    def test_the_disk_guard_stops_a_sweep_before_anything_runs(self, repo, monkeypatch):
        import pysuto.pipeline as pl
        monkeypatch.setattr(pl.shutil, "disk_usage",
                            lambda _p: SimpleNamespace(total=0, used=0, free=4 * 1024 ** 3))
        sweep = Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.01, 0.02])], mode="grid")
        with pytest.raises(RuntimeError, match="GB"):
            sweep.run("s6")
        assert not (repo.root / "data" / "proc" / "sweep").exists()


class TestSweepKeepsOnlyItsLastStep:

    @pytest.fixture
    def shm(self, tmp_path_factory):
        return tmp_path_factory.mktemp("shm")

    def _sweep(self, repo, shm, values=(0.01, 0.02)):
        return Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", list(values))], mode="grid",
                     keep_intermediate=False, scratch_dir=str(shm))

    def test_only_the_opt_runs_are_left_and_the_scratch_store_is_emptied(self, repo, shm):
        sid = self._sweep(repo, shm).run("k1")
        pts = _sweeps(repo).load_manifest(sid)["points"]
        assert [p["status"] for p in pts] == ["done", "done"]
        assert _runs(repo, "imp") == [repo.base.imp]
        assert _runs(repo, "const") == [repo.base.const]
        assert sorted(p["runs"]["opt"] for p in pts) == sorted(
            set(_runs(repo, "opt")) - {repo.base.opt})
        assert all(p["runs"]["const"] for p in pts)          # the lineage is recorded
        assert not (shm / sid).exists()

    def test_a_scratch_run_lives_until_the_last_point_that_reuses_it(self, repo, shm):
        """Both points vary only const, so the second reuses the first's imp run."""
        sid = self._sweep(repo, shm).run("k2")
        pts = _sweeps(repo).load_manifest(sid)["points"]
        assert pts[1]["reused"] == ["imp"]
        assert pts[0]["runs"]["imp"] == pts[1]["runs"]["imp"]

    def test_resume_reruns_a_step_whose_scratch_run_is_gone(self, repo, shm, monkeypatch):
        monkeypatch.setenv("FAKE_FAIL_SET", "ANCHOR_CV=0.02")
        sweep = self._sweep(repo, shm)
        sid = sweep.run("k3")
        first_imp = _sweeps(repo).load_manifest(sid)["points"][0]["runs"]["imp"]
        monkeypatch.delenv("FAKE_FAIL_SET")
        sweep.run("k3", resume=sid)
        pts = _sweeps(repo).load_manifest(sid)["points"]
        assert pts[1]["status"] == "done" and pts[1]["reused"] == []
        assert pts[1]["runs"]["imp"] != first_imp
        assert not (shm / sid).exists()

    def test_a_sweep_that_keeps_every_run_deletes_none_from_a_callers_run_dir(
            self, repo, shm):
        dirs = {"imp": str(shm / "imp"), "const": str(shm / "const")}
        Sweep(_pipeline(repo, run_dirs=dirs), [Axis("const.ANCHOR_CV", [0.01, 0.02])],
              mode="grid").run("k4")
        assert len(list((shm / "imp").iterdir())) == 1
        assert len(list((shm / "const").iterdir())) == 2

    def test_no_scratch_run_remains_after_the_sweep(self, repo, shm):
        self._sweep(repo, shm).run("k5")
        assert list(shm.iterdir()) == []

    def test_a_scratch_run_that_survives_its_deletion_raises(self, repo, shm, monkeypatch):
        """A deletion that leaves a run behind (Windows, open files) is not silent (#295)."""
        monkeypatch.setattr("pysuto.pipeline.shutil.rmtree", lambda path: None)
        with pytest.raises(RuntimeError, match="still there"):
            self._sweep(repo, shm).run("k6")

    def test_a_scratch_run_that_cannot_be_deleted_raises(self, repo, shm, monkeypatch):
        def refuse(path):
            raise PermissionError("in use")
        monkeypatch.setattr("pysuto.pipeline.shutil.rmtree", refuse)
        with pytest.raises(RuntimeError, match="could not delete"):
            self._sweep(repo, shm).run("k7")

    def test_the_default_store_is_dev_shm_where_it_exists(self, monkeypatch):
        monkeypatch.setattr("pysuto.pipeline.os.path.isdir", lambda p: p == "/dev/shm")
        assert default_scratch_dir() == "/dev/shm/pysuto-sweep"

    def test_the_default_store_is_under_the_temp_dir_without_dev_shm(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr("pysuto.pipeline.os.path.isdir", lambda p: False)
        monkeypatch.setattr("pysuto.pipeline.tempfile.gettempdir", lambda: str(tmp_path))
        assert default_scratch_dir() == os.path.join(str(tmp_path), "pysuto-sweep")

    def test_keeping_only_the_last_step_needs_a_scratch_dir(self, repo):
        with pytest.raises(ValueError, match="scratch_dir"):
            Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.01])], mode="grid",
                  keep_intermediate=False)


# =============================================================================
# The step child's PYTHONPATH (#186; found by CI's first run, #196)
# =============================================================================

def _package_dir() -> Path:
    import pysuto
    return Path(pysuto.__file__).resolve().parents[1]


def test_a_source_tree_goes_first_on_the_step_childs_pythonpath(monkeypatch):
    import pysuto.pipeline as pipeline
    monkeypatch.setattr(site, "getsitepackages", lambda: [])
    monkeypatch.setattr(site, "getusersitepackages", lambda: "/nonexistent/user-site")
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    path = pipeline._child_env()["PYTHONPATH"].split(os.pathsep)
    assert path == [str(_package_dir()), "/elsewhere"]


def test_an_installed_package_stays_off_the_childs_pythonpath_through_a_symlink(
        monkeypatch, tmp_path):
    import pysuto.pipeline as pipeline
    link = tmp_path / "site-packages"
    link.symlink_to(_package_dir(), target_is_directory=True)
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(link)])
    monkeypatch.delenv("PYTHONPATH", raising=False)
    assert "PYTHONPATH" not in pipeline._child_env()


class TestPipelineHoldsTheStageLock:
    """CLAUDE.md "Data, registries & artefacts": every step of a pipeline takes
    ``<data-dir>/proc/.stage.lock`` (#101); dropping the ``with`` must fail a test (#279)."""

    def test_a_step_is_refused_while_another_driver_holds_the_lock(self, repo):
        from pysuto.registry import LockHeld, stage_lock
        proc = repo.root / "data" / "proc"
        pipe = Pipeline(steps=("imp",), base=repo.base, cwd=str(repo.root),
                        log_dir=str(repo.root / "logs"), case="stub")
        with stage_lock("run_solver", root=str(proc)):
            with pytest.raises(LockHeld, match="run_solver"):
                pipe.run({}, label="locked")
        assert pipe.run({}, label="free").imp          # released: the step runs

    def test_the_child_inherits_the_holders_pid_so_a_builder_script_joins_the_hold(
            self, repo, monkeypatch):
        """``_launch`` marks the pipeline process as the lock's holder in the child's
        environment; a ``stage_lock`` there neither refuses nor removes it (#279)."""
        import pysuto.pipeline as pl
        from pysuto.registry import stage_lock
        from pysuto.registry.lock import HOLDER_ENV
        monkeypatch.undo()
        monkeypatch.setattr(pl, "resolve_case", resolve)
        seen = {}

        def run(cmd, **kw):
            seen["env"] = kw["env"]
            open(cmd[-1].split("=", 1)[1], "w").write("opt_x\n")
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.setattr(pl.subprocess, "run", run)
        _pipeline(repo, steps=("opt",)).run({}, label="env")
        assert seen["env"][HOLDER_ENV] == str(os.getpid())
        proc = repo.root / "data" / "proc"
        with stage_lock("pipeline_opt", root=str(proc)):         # the parent's hold
            monkeypatch.setenv(HOLDER_ENV, str(os.getpid()))
            with stage_lock("build_trade_shares", root=str(proc)) as path:
                assert os.path.exists(path)
            assert os.path.exists(path)              # the builder left the lock in place


class TestPipelineAndSweepRefusals:
    """The build-time raises of ``Pipeline``, ``Axis`` and ``Sweep`` and the disk guards
    that no other test reaches (#279)."""

    def test_a_pipeline_without_a_base_or_a_data_dir_for_feed_is_refused(
            self, repo, monkeypatch):
        with pytest.raises(ValueError, match="needs a base chain"):
            Pipeline(steps=("imp",), cwd=str(repo.root), case="stub")
        stage1 = SimpleNamespace(id="stub", acc_id="stub", stage1=lambda d: {})
        monkeypatch.setattr("pysuto.pipeline.resolve_case", lambda ref: stage1)
        with pytest.raises(ValueError, match="pass data_dir"):
            Pipeline(steps=("feed",), cwd=str(repo.root), case="stub")

    @pytest.mark.parametrize("axes, kw, err", [
        ([], {"mode": "grid"}, "at least one axis"),
        ([Axis("imp.Q_REG", [1, 2])], {"n_points": 0, "seed": 1}, "positive int"),
        ([Axis("imp.Q_REG", [1, 2])], {"n_points": 2.5, "seed": 1}, "positive int"),
    ])
    def test_a_sweep_with_no_axis_or_a_bad_point_count_is_refused(
            self, repo, axes, kw, err):
        with pytest.raises(ValueError, match=err):
            Sweep(_pipeline(repo), axes, **kw)

    def test_an_axis_without_keys_and_an_empty_interval_are_refused(self):
        with pytest.raises(ValueError, match="at least one key"):
            Axis((), [1])
        with pytest.raises(ValueError, match="lo < hi"):
            Axis.interval("imp.Q_REG", 2.0, 1.0)

    def test_the_scratch_store_is_checked_for_one_points_dropped_runs(
            self, repo, monkeypatch, tmp_path_factory):
        import pysuto.pipeline as pl
        shm = tmp_path_factory.mktemp("shm")
        sweep = Sweep(_pipeline(repo), [Axis("const.ANCHOR_CV", [0.01, 0.02])], mode="grid",
                      keep_intermediate=False, scratch_dir=str(shm))
        free = {str(repo.root): 100.0, str(shm): 0.1}
        monkeypatch.setattr(pl.shutil, "disk_usage", lambda p: SimpleNamespace(
            total=0, used=0, free=free[str(p)] * 1024 ** 3))
        with pytest.raises(RuntimeError, match="scratch store"):
            sweep.run("scratch")
