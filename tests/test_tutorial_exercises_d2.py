"""test_tutorial_exercises_d2.py
==============================
The exercises that chapters 01-03 of the tutorial add: a prediction each (1.2, 2.2, 3.2),
multiple choice, scored against the run tree. Each check accepts the reference option,
explains every wrong one and shows "not attempted" for an untouched skeleton. The stages
run through their library calls (``run_feed``, ``run_imp``, ``run_const``), as the chapters
run them.
"""

from __future__ import annotations

import numpy as np
import pytest

from pysuto.registry import ConstraintRunRegistry
from pysuto.stages import run_const, run_feed, run_imp
from pysuto.tutorial import toy, toy_score

CHECKS = {"1.2": toy_score.check_1_2, "2.2": toy_score.check_2_2,
          "3.2": toy_score.check_3_2}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """Stages 1 to 3 of the toy, run through the library calls."""
    root = tmp_path_factory.mktemp("toy_d2")
    feed_ids = run_feed(toy.CASE, data_dir=str(root)).splitlines()
    imp_id   = run_imp(toy.CASE, feed_ids, toy.LABEL, data_dir=str(root),
                       strict_scope=True)
    run_const(toy.CASE, imp_id, toy.LABEL, data_dir=str(root))
    return root


def test_the_library_calls_run_the_same_chain_as_the_runner(root, tmp_path):
    runner = toy.ToyRun(tmp_path)
    runner.stage3(runner.stage2(runner.stage1()))
    a = ConstraintRunRegistry(str(root / "proc" / "const"))
    b = ConstraintRunRegistry(str(tmp_path / "proc" / "const"))
    ra, rb = a.load(toy.latest_run_id(a)), b.load(toy.latest_run_id(b))
    assert ra.G.shape == rb.G.shape and (ra.G != rb.G).nnz == 0
    np.testing.assert_array_equal(ra.a0, rb.a0)
    np.testing.assert_array_equal(ra.sigma_a, rb.sigma_a)


@pytest.mark.parametrize("key", sorted(CHECKS))
def test_an_untouched_skeleton_shows_not_attempted(key):
    assert "not attempted" in CHECKS[key]("no/such/tree", ...)


def test_the_references_are_the_options_the_run_tree_gives(root):
    assert toy_score._ref_1_2(root) == "b"      # only the Bureau pools two source edges
    assert toy_score._ref_2_2(root) == "b"      # the Bureau states the smaller σ: larger Ω
    assert toy_score._ref_3_2(root) == "c"      # the prior breaks most hard rows


@pytest.mark.parametrize("key", sorted(CHECKS))
def test_a_check_accepts_the_reference_and_explains_every_wrong_option(root, key):
    right = toy_score._REFERENCES[key](root)
    assert CHECKS[key](root, right).startswith(f"✓ {key}")
    feedback = set()
    for option in sorted(set("abc") - {right}):
        with pytest.raises(AssertionError) as err:
            CHECKS[key](root, option)
        feedback.add(str(err.value))
    assert len(feedback) == 2
    with pytest.raises(ValueError, match="'z'"):
        CHECKS[key](root, "z")


def test_solution_returns_the_source_of_each_new_reference():
    for key in CHECKS:
        assert toy_score.solution(key).startswith(f"def _ref_{key.replace('.', '_')}(")
