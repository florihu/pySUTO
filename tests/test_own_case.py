"""test_own_case.py
==================
Chapter ``10_your_case``: the case that a reader writes outside the package. The test runs
the code cells of the shipped notebook in a temporary folder, in order. It handles the
two IPython forms the chapter uses (``%%writefile`` and a ``!`` command) itself, so the
case runs through ``python -m pysuto`` as a child process, as it does in Jupyter. It then
checks what the chapter teaches: the case file imports nothing from
``pysuto.tutorial``, the two sources conflict, the exercise names the edge that gives way,
and a knob turned with ``--set`` is recorded and moves the posterior.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from pysuto.tutorial import PACKAGE_DIR, toy_score

NOTEBOOK = PACKAGE_DIR / "10_your_case.ipynb"


def _code_cells() -> list:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def _bang(source: str, ns: dict) -> None:
    """Run a cell that is one ``!`` command with this interpreter. Its ``{expr}`` parts are
    evaluated in ``ns``, as IPython does; ``>`` is the shell's."""
    line = source.splitlines()[0][1:]
    line = re.sub(r"\{([^}]+)\}", lambda m: str(eval(m.group(1), ns)), line)
    assert line.startswith("python ")
    subprocess.run(f'"{sys.executable}" {line[len("python "):]}', shell=True, check=True)


@pytest.fixture(scope="module")
def chapter(tmp_path_factory):
    """The notebook's code cells, run in a temporary folder; their namespace."""
    folder = tmp_path_factory.mktemp("own_case")
    (folder / "params_template.csv").write_bytes(
        (PACKAGE_DIR / "params_template.csv").read_bytes())
    ns: dict = {}
    here = Path.cwd()
    try:
        import os
        os.chdir(folder)
        for source in _code_cells():
            if "ToyRun(" in source:         # the record of the toy chain: no toy run here
                continue
            first = source.splitlines()[0]
            if first.startswith("%%writefile"):
                mode = "a" if " -a " in first else "w"
                with open("my_case.py", mode, encoding="utf-8") as f:
                    f.write("\n".join(source.splitlines()[1:]) + "\n")
            elif first.startswith("!"):
                _bang(source, ns)
            else:
                exec(compile(source, "<10_your_case>", "exec"), ns)
    finally:
        os.chdir(here)
    ns["folder"] = folder
    return ns


def test_the_case_file_imports_nothing_from_the_tutorial(chapter):
    tree = ast.parse((chapter["folder"] / "my_case.py").read_text(encoding="utf-8"))
    modules = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    modules += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import)
                for a in n.names]
    assert modules and not [m for m in modules if m and "tutorial" in m]
    assert all(m.split(".")[0] in {"__future__", "dataclasses", "typing", "pandas", "pysuto"}
               for m in modules)


def test_the_chain_runs_all_six_stages_from_the_command(chapter):
    assert set(chapter["ids"]) == {"feed", "imp", "const", "opt", "uncprop", "psut"}
    assert len(list((chapter["folder"] / "runs" / "my_case" / "logs" / "pipeline").iterdir())) == 6


def test_two_feeds_disagree_and_the_exercise_names_the_edge_that_gives_way(chapter):
    folder, ids = chapter["folder"], chapter["ids"]
    table = chapter["table"].set_index(["from_sector", "to_sector"])
    change = table["change, %"].abs()
    assert change.idxmax() == ("Concentrate", "Use")     # the meter's edge
    assert round(change.max()) == 24 and change.drop(("Concentrate", "Use")).max() < 1
    root = folder / "runs" / "my_case"
    assert toy_score._ref_10_1(root, ids["opt"]) == "d"
    assert toy_score.check_10_1(root, ids["opt"], "d").startswith("✓ 10.1")
    feedback = set()
    for option in "abc":
        with pytest.raises(AssertionError) as err:
            toy_score.check_10_1(root, ids["opt"], option)
        feedback.add(str(err.value))
    assert len(feedback) == 3
    with pytest.raises(ValueError, match="'z'"):
        toy_score.check_10_1(root, ids["opt"], "z")
    assert "not attempted" in toy_score.check_10_1(root, ids["opt"], ...)
    assert toy_score.solution("10.1").startswith("def _ref_10_1(")


def test_a_knob_turned_with_set_is_recorded_and_moves_the_posterior(chapter):
    root = chapter["folder"] / "runs" / "my_case"

    def sidecar(stage, run_id):
        return json.loads((root / "proc" / stage / run_id / "metadata.json").read_text())

    record = sidecar("const", chapter["const_id"])["stage_config"]
    assert record["sigma_a_cv_min"] == 0.25 and record["overrides"] == {"SIGMA_A_CV_MIN": 0.25}
    base = sidecar("const", chapter["ids"]["const"])["stage_config"]
    assert base["sigma_a_cv_min"] == 0.001 and base["overrides"] == {}
    knob = chapter["knob"]
    gauge = ("Deposit", "Mill")
    assert abs(knob.loc[gauge, "change, floor 0.25, %"]) \
        > 5 * abs(knob.loc[gauge, "change, %"])
    assert round(knob.loc[gauge, "change, floor 0.25, %"]) == -4
    assert round(knob.loc[("Concentrate", "Use"), "change, floor 0.25, %"]) == 19
