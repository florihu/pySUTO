"""test_step_commands.py — the stage subcommands of ``python -m pysuto`` run the toy case
(#124, #244).

One module-scoped chain seeds the toy's Stage 1 (the case's own ``run_stage1``) into a
data dir under ``tmp_path`` and runs the five stage subcommands as subprocesses with
``--case toy --data-dir …`` from an empty working directory, which must hold no ``data/``
afterwards. The chain is compared with the toy's own ``run_stage4`` on the same const run
(the commands add no policy to the library) and with the numbers of ``test_toy_case.py``.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pysuto.case import resolve_case
from pysuto.tutorial import toy, toy_score, toy_world
from pysuto.registry import (ConstraintRunRegistry, ImputationRunRegistry,
                             OptimRunRegistry, PsutRunRegistry, UncPropRunRegistry)

REPO = Path(__file__).resolve().parents[1]


def _command(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pysuto", *args], cwd=str(cwd),
                          capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONPATH": str(REPO / "src")})


def _run(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    proc = _command(cwd, *args)
    assert proc.returncode == 0, (f"{args[0]} failed:\n{proc.stdout[-1500:]}\n"
                                  f"{proc.stderr[-3000:]}")
    return proc


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """The toy's Stage 1, then Stages 2–6 through the subcommands."""
    root, cwd = tmp_path_factory.mktemp("toy_data"), tmp_path_factory.mktemp("cwd")
    feeds = toy.ToyRun(root).stage1()
    case  = ["--case", "toy", "--data-dir", str(root)]
    ids   = {"feed": feeds}

    def run_id(name: str, *args: str) -> str:
        path = cwd / f"{name}.id"
        _run(cwd, *args, "--run-id-file", str(path))
        return path.read_text().strip()

    ids["imp"] = run_id("imp", "imp", *case, "--label", "toy",
                        *[a for f in feeds for a in ("--feed-run-id", f)])
    ids["const"] = run_id("const", "const", *case, "--imp-run-id", ids["imp"],
                          "--label", "toy")
    ids["opt"] = run_id("opt", "opt", *case, "--const-run-id", ids["const"],
                        "--label", "toy")
    ids["uncprop"] = run_id("uncprop", "uncprop", *case, "--opt-run-id", ids["opt"],
                            "--label", "toy")
    ids["psut"] = run_id("psut", "psut", *case, "--opt-run-id", ids["opt"],
                         "--label", "toy")
    return {"root": root, "cwd": cwd, "ids": ids}


def test_the_commands_write_nothing_under_the_working_directory_s_data(chain):
    assert not (chain["cwd"] / "data").exists()
    for stage in ("imp", "const", "opt", "uncprop", "psut"):
        assert (chain["root"] / "proc" / stage).is_dir()


def test_every_sidecar_records_the_case_id(chain):
    root, ids = chain["root"], chain["ids"]
    registries = {"imp": ImputationRunRegistry, "const": ConstraintRunRegistry,
                  "opt": OptimRunRegistry, "uncprop": UncPropRunRegistry,
                  "psut": PsutRunRegistry}
    for stage, registry in registries.items():
        sidecar = registry(str(root / "proc" / stage)).load_sidecar(ids[stage])
        assert sidecar["stage_config"]["case"]["id"] == "toy", stage


def test_the_command_chain_reproduces_the_toy_s_own_numbers(chain):
    """Same posterior as ``ToyRun.stage4`` on the same const run, and the scoreboard of
    ``test_toy_case.py``: the planted leg leads the soft residuals and 394 of the 420
    edges lie inside their interval (396 from #60's hooks to #204, which added the
    non-negativity rows)."""
    root, ids = chain["root"], chain["ids"]
    own = toy.ToyRun(root).stage4(ids["const"])
    registry = OptimRunRegistry(str(root / "proc" / "opt"))
    theirs, ours = registry.load(ids["opt"]), registry.load(own)
    assert set(theirs) == set(ours) == set(toy_world.YEARS)
    for t in toy_world.YEARS:
        assert theirs[t].solver_status == "solved"
        np.testing.assert_allclose(theirs[t].F_opt, ours[t].F_opt, rtol=1e-6, atol=1e-8)
    soft = toy_score.soft_residuals(toy.ToyRun(root), ids["opt"])
    assert soft.iloc[0]["z"] == pytest.approx(-4.779, abs=5e-4)
    board = toy_score.scoreboard(toy.ToyRun(root), ids)
    assert round(board.coverage() * 420) == 394


def _arrays(run_dir: Path) -> dict:
    """Every stored array and table of a run directory (its diagnostics left out), by
    file and key."""
    out = {}
    for path in sorted(run_dir.rglob("*")):
        name = str(path.relative_to(run_dir))
        if "diag" in path.relative_to(run_dir).parts:
            continue
        if path.suffix == ".parquet":
            out[(name, None)] = pd.read_parquet(path)
        elif path.suffix in (".npy", ".npz"):
            data = np.load(path, allow_pickle=True)
            for key in ([None] if path.suffix == ".npy" else list(data.keys())):
                out[(name, key)] = data if key is None else data[key]
    return out


def _same(a, b) -> bool:
    if isinstance(a, pd.DataFrame):
        return a.equals(b)
    return np.array_equal(a, b, equal_nan=a.dtype.kind == "f")     # a NaN equals itself


def test_the_library_stages_4_to_6_reproduce_the_command_chain_bit_for_bit(chain):
    """#186: ``stages.run_opt`` / ``run_uncprop`` / ``run_psut`` called in this process
    on the command chain's const run write the arrays the commands wrote."""
    from pysuto import stages
    root, ids = chain["root"], chain["ids"]
    toy_case = resolve_case("toy")         # the commands' case carries its provenance (#187)
    opt = stages.run_opt(toy_case, ids["const"], "toy", data_dir=str(root))
    unc = stages.run_uncprop(toy_case, opt, "toy", data_dir=str(root))
    psut = stages.run_psut(toy_case, opt, "toy", data_dir=str(root))
    for stage, mine, theirs in (("opt", opt, ids["opt"]), ("uncprop", unc, ids["uncprop"]),
                                ("psut", psut, ids["psut"])):
        a, b = _arrays(root / "proc" / stage / mine), _arrays(root / "proc" / stage / theirs)
        assert a.keys() == b.keys() and a, stage
        assert all(_same(a[k], b[k]) for k in a), stage
    side = lambda reg, i: reg(str(root / "proc" / i[0])).load_sidecar(i[1])
    assert side(OptimRunRegistry, ("opt", opt))["stage_config"] == \
        side(OptimRunRegistry, ("opt", ids["opt"]))["stage_config"]


def test_a_stage_4_knob_override_beats_the_case_and_is_checked(chain):
    from pysuto import stages
    with pytest.raises(KeyError, match="NOT_A_KNOB"):
        stages.run_opt(toy.CASE, "const_x", overrides={"NOT_A_KNOB": 1},
                       data_dir=str(chain["root"]))
    with pytest.raises(TypeError, match="QP_VARIABLES"):
        stages.run_opt(toy.CASE, "const_x", overrides={"QP_VARIABLES": 3},
                       data_dir=str(chain["root"]))


def test_the_psut_primary_defaults_to_the_acc_s_content_valuation(chain):
    root, ids = chain["root"], chain["ids"]
    psut = PsutRunRegistry(str(root / "proc" / "psut")).load(ids["psut"])
    assert psut.primary == toy_world.CONTENT


def test_a_step_refuses_an_unknown_case_with_a_usage_error(tmp_path):
    proc = _command(tmp_path, "opt", "--case", "nope", "--const-run-id", "const_x",
                    "--data-dir", str(tmp_path))
    assert proc.returncode == 2 and "unknown case 'nope'" in proc.stderr


# ---------------------------------------------------------------------------
# The library holds no copper default the toy has to override (#124)
# ---------------------------------------------------------------------------

def test_the_engine_knobs_exempt_no_sector_from_the_anchor_by_default():
    from dataclasses import MISSING, fields
    from pysuto.constraints.engine import EngineKnobs
    defaults = {f.name: f.default for f in fields(EngineKnobs)}
    assert defaults["nodata_anchor_exclude_sectors"] is MISSING
    assert defaults["pin_exclude_sectors"] is MISSING


def test_saving_a_weight_matrix_to_a_path_creates_no_default_directory(tmp_path,
                                                                       monkeypatch):
    acc  = toy_world.build_acc(tmp_path / "acc")
    feed = toy_world.make_feeds(toy_world.truth())["survey"]
    wm   = toy_world.feed_steps(feed, acc, toy.CASE.imp.P_PROP)[1]
    monkeypatch.chdir(tmp_path)
    wm.save(path=str(tmp_path / "out" / "wm.pkl"))
    assert (tmp_path / "out" / "wm.pkl").is_file()
    assert not (tmp_path / "data").exists()


def test_building_an_acc_prints_nothing(tmp_path, capsys):
    toy_world.build_acc(tmp_path)
    assert capsys.readouterr().out == ""


def test_the_default_diagnostic_year_is_the_first_year_of_the_run(chain):
    from pysuto.diag import ConstDiagnostic
    from pysuto.diag.stats.const import ConstStatsDiagnostic
    cr = ConstraintRunRegistry(str(chain["root"] / "proc" / "const")).load(
        chain["ids"]["const"])
    assert ConstDiagnostic(cr).year == toy_world.YEARS[0]
    assert ConstStatsDiagnostic(cr).years == [toy_world.YEARS[0]]


def test_the_opt_sidecar_records_the_case_s_driver_knobs(chain):
    sidecar = OptimRunRegistry(str(chain["root"] / "proc" / "opt")).load_sidecar(
        chain["ids"]["opt"])
    assert sidecar["stage_config"]["case_knobs"] == {"QP_VARIABLES": "flows"}


def test_the_opt_sidecar_records_every_knob_of_the_stage(chain):
    from pysuto.knobs import OptKnobs
    cfg = OptimRunRegistry(str(chain["root"] / "proc" / "opt")).load_sidecar(
        chain["ids"]["opt"])["stage_config"]
    for key in OptKnobs().recorded():
        assert key in cfg, key
    assert cfg["timesteps"] is None and cfg["qp_variables"] == "flows"


def test_a_stage_5_knob_is_set_on_the_command_line_and_recorded(chain):
    """#260: ALPHA, BIND_TOL, RANK_TOL and EXCLUDE_SCALE_TOTALS were constants no
    command could reach."""
    root, cwd = chain["root"], chain["cwd"]
    registry = UncPropRunRegistry(str(root / "proc" / "uncprop"))
    default = registry.load_sidecar(chain["ids"]["uncprop"])["stage_config"]
    assert (default["alpha"], default["exclude_scale_totals"]) == (0.05, False)
    assert default["overrides"] == {}
    path = cwd / "unc_set.id"
    _run(cwd, "uncprop", "--case", "toy", "--data-dir", str(root), "--opt-run-id",
         chain["ids"]["opt"], "--set", "ALPHA=0.1", "--set", "BIND_TOL=1e-5",
         "--set", "EXCLUDE_SCALE_TOTALS=True", "--run-id-file", str(path))
    cfg = UncPropRunRegistry(str(root / "proc" / "uncprop")).load_sidecar(
        path.read_text().strip())["stage_config"]
    assert (cfg["alpha"], cfg["bind_tol"], cfg["exclude_scale_totals"]) == (0.1, 1e-5, True)
    assert cfg["rank_tol"] == default["rank_tol"]
    assert cfg["overrides"] == {"ALPHA": 0.1, "BIND_TOL": 1e-5,
                                "EXCLUDE_SCALE_TOTALS": True}


def test_a_str_knob_with_a_none_default_takes_a_bare_word_and_is_recorded(chain):
    """``--set PRIMARY=Gross`` needs no quotes on a case that sets no PRIMARY."""
    root, cwd = chain["root"], chain["cwd"]
    default = PsutRunRegistry(str(root / "proc" / "psut")).load_sidecar(
        chain["ids"]["psut"])["stage_config"]
    assert default["overrides"] == {} and default["primary"] == toy.CONTENT
    path = cwd / "psut_set.id"
    _run(cwd, "psut", "--case", "toy", "--data-dir", str(root), "--opt-run-id",
         chain["ids"]["opt"], "--set", "PRIMARY=Gross", "--run-id-file", str(path))
    cfg = PsutRunRegistry(str(root / "proc" / "psut")).load_sidecar(
        path.read_text().strip())["stage_config"]
    assert cfg["primary"] == "Gross" and cfg["overrides"] == {"PRIMARY": "Gross"}


def test_a_stage_5_knob_of_the_wrong_type_fails_before_anything_is_loaded(chain):
    proc = _command(chain["cwd"], "uncprop", "--case", "toy", "--data-dir",
                    str(chain["root"]), "--opt-run-id", chain["ids"]["opt"],
                    "--set", "ALPHA='x'")
    assert proc.returncode == 2 and "ALPHA" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_stage_3_refuses_a_p_prop_that_differs_from_the_one_its_imp_run_recorded(chain):
    """#141: ``const --set P_PROP=1.5`` over a p = 1.3 imp run raises, naming both values."""
    proc = _command(chain["cwd"], "const", "--case", "toy",
                    "--data-dir", str(chain["root"]), "--imp-run-id", chain["ids"]["imp"],
                    "--set", "P_PROP=1.5", "--label", "toy")
    assert proc.returncode != 0
    assert "P_PROP" in proc.stderr and "1.5" in proc.stderr and "1.3" in proc.stderr


# ---------------------------------------------------------------------------
# The diagnostic commands read the command chain from its data dir
# ---------------------------------------------------------------------------

def test_solver_stats_writes_the_row_level_csvs_of_an_opt_run(chain):
    _run(chain["cwd"], "solver-stats", chain["ids"]["opt"], "--data-dir",
         str(chain["root"]), "--years", str(toy_world.YEARS[0]))
    diag = chain["root"] / "proc" / "opt" / chain["ids"]["opt"] / "diag"
    assert any(p.name.startswith("edges_") for p in diag.glob("*.csv"))
    assert any(p.name.startswith("constraints_") for p in diag.glob("*.csv"))


def test_solve_diag_renders_the_portfolio_of_an_opt_run(chain):
    diag = chain["root"] / "proc" / "opt" / chain["ids"]["opt"] / "diag"
    before = {p.name: p.stat().st_mtime_ns for p in diag.glob("*.png")}
    _run(chain["cwd"], "solve-diag", chain["ids"]["opt"], "--data-dir", str(chain["root"]))
    after = {p.name: p.stat().st_mtime_ns for p in diag.glob("*.png")}
    assert after and set(before) <= set(after)
    assert any(after[n] != before[n] for n in before)             # re-rendered


def test_uncprop_diag_renders_the_portfolio_of_an_uncprop_run(chain):
    _run(chain["cwd"], "uncprop-diag", chain["ids"]["uncprop"], "--data-dir",
         str(chain["root"]))
    diag = chain["root"] / "proc" / "uncprop" / chain["ids"]["uncprop"] / "diag"
    assert (diag / "birge.csv").is_file()
