"""
test_toy_ext.py
===============
The toy case's extras (#61, :mod:`pysuto.tutorial.toy_ext`): the three ``break_*``
experiments and the three seam examples. One module-scoped base chain (Stages 1-5) in a
temporary run tree; every experiment runs into that tree under its own registry label.
The assertions are the qualitative facts the notebooks teach, not the numbers of one run.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import textwrap

import numpy as np
import pandas as pd
import pytest

from pysuto.tutorial import toy, toy_ext, toy_score, toy_world
from pysuto.impute.ledger import run_imputer
from pysuto.registry import (ConstraintRunRegistry, DataFeedRegistry,
                             OptimRunRegistry)


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """The toy chain, Stages 1-5, in a temporary run tree; its run ids."""
    root = tmp_path_factory.mktemp("toy_ext")
    feed = toy.ToyRun(root).stage1()
    imp  = toy.ToyRun(root).stage2(feed)
    const = toy.ToyRun(root).stage3(imp)
    opt  = toy.ToyRun(root).stage4(const)
    uncprop = toy.ToyRun(root).stage5(opt)
    return {"root": root, "run": toy.ToyRun(root),
            "base": {"imp": imp, "const": const, "opt": opt, "uncprop": uncprop}}


def _core_latest(root) -> dict:
    """The latest ``"toy"``-labelled run of each stage: what the core chapters read."""
    return toy_ext.base_ids(toy.ToyRun(root))


@pytest.fixture(scope="module")
def contradiction(tree):
    return toy_ext.break_contradiction(tree["run"], row_cvs=(0.01, 1.0))


def test_the_variant_refuses_the_core_label(tmp_path):
    with pytest.raises(ValueError, match="core label"):
        toy.ToyRun(tmp_path).variant(toy.LABEL)


def test_a_variant_is_a_value_and_touches_no_module_global(tmp_path):
    core    = toy.ToyRun(tmp_path)
    other   = dataclasses.replace(toy.CASE, id="other")
    variant = core.variant("x", other)
    assert (variant.root, variant.label, variant.case) == (core.root, "x", other)
    assert (core.label, core.case) == (toy.LABEL, toy.CASE)
    assert core.variant("y").case is toy.CASE       # the case defaults to the run's
    assert (toy.LABEL, toy.CASE.id) == ("toy", "toy")


def test_a_variant_refuses_stage_1_and_registers_its_feed_under_its_label(tree):
    core, exp = tree["run"], tree["run"].variant("toy_t_variant")
    with pytest.raises(ValueError, match="core feeds"):
        exp.stage1()
    feed = toy_world.make_feeds(toy_world.truth(toy_world.SEED))["survey"]
    run_id = exp.register_feed(feed, "t_variant_survey")
    reg = DataFeedRegistry(odir=str(core.tree["feed"]))
    reg.load_index()
    assert reg.latest_by_label("t_variant_survey").run_id == run_id
    assert reg.latest_by_label("survey").run_id == core.feed_run_ids(
        tree["base"]["imp"])["survey"]               # the core's survey is unchanged


def test_latest_selects_by_the_runs_own_label(tree):
    core = toy.ToyRun(tree["root"])
    assert {s: core.latest(s) for s in tree["base"]} == tree["base"]
    with pytest.raises(KeyError, match="no 'nothing' run"):
        core.variant("nothing").latest("opt")


# =============================================================================
# break_contradiction
# =============================================================================

def test_loosening_the_contradicted_row_hides_its_residual(contradiction):
    t = contradiction["table"]
    assert list(t.index) == ["base", "cv=0.01", "cv=1", "fixed"]
    tight, loose = t.loc["cv=0.01", "planted_row_z"], t.loc["cv=1", "planted_row_z"]
    assert abs(tight) > 10.0                    # copper's failure: a residual of tens of σ
    assert abs(loose) < abs(tight) / 20.0       # a hundredfold σ, a residual to match


def test_loosening_the_row_leaves_the_solution_where_it_was(contradiction):
    t = contradiction["table"]
    tight, loose = t.loc["cv=0.01"], t.loc["cv=1"]
    # σ moved the residual by two orders of magnitude and the planted edge by under 1 %
    # of its truth: the hard balance, not the anchor's σ, decides where the mass goes
    assert abs(tight["planted_a_star"] - loose["planted_a_star"]) \
        < 0.01 * tight["planted_truth"]
    assert loose["coverage"] == pytest.approx(tight["coverage"], abs=0.003)


def test_the_anchors_cost_coverage_at_every_row_cv(contradiction):
    t = contradiction["table"]
    assert (t.loc[["cv=0.01", "cv=1", "fixed"], "coverage"]
            < t.loc["base", "coverage"]).all()


def test_fixing_the_input_removes_the_residual(contradiction):
    t = contradiction["table"]
    assert abs(t.loc["fixed", "planted_row_z"]) < 1.0
    assert abs(t.loc["fixed", "planted_row_z"]) \
        < abs(t.loc["cv=0.01", "planted_row_z"]) / 20.0


def test_check_8_2_accepts_the_table_s_z_ratio_and_rejects_another(contradiction):
    t      = contradiction["table"]
    factor = t.loc["cv=0.01", "planted_row_z"] / t.loc["cv=1", "planted_row_z"]
    assert toy_score.check_8_2(t, factor).startswith("✓ 8.2")
    with pytest.raises(AssertionError):
        toy_score.check_8_2(t, factor * 1.1)
    assert "not attempted" in toy_score.check_8_2(t, ...)
    assert toy_score.solution("8.2").startswith("def _ref_8_2(")


def test_check_8_1_explains_every_option_and_rejects_the_wrong_ones(tree, contradiction):
    root = tree["root"]
    t = contradiction["table"]
    right = toy_score._ref_8_1(t)
    assert right == "c"                  # the anchors cost coverage
    assert toy_score.check_8_1(root, right).startswith("✓ 8.1")
    feedback = set()
    for option in "ab":
        with pytest.raises(AssertionError) as err:
            toy_score.check_8_1(root, option)
        feedback.add(str(err.value))
    assert len(feedback) == 2
    with pytest.raises(ValueError, match="'z'"):
        toy_score.check_8_1(root, "z")
    assert "not attempted" in toy_score.check_8_1(root, ...)
    assert toy_score.solution("8.1").startswith("def _ref_8_1(")


def test_check_8_1_before_the_variants_run_says_to_run_them_and_raises_nothing(tmp_path):
    assert "have not run yet" in toy_score.check_8_1(tmp_path, "c")
    assert "have not run yet" in toy_score.check_8_1(tmp_path, "z")


def test_an_experiment_never_becomes_the_latest_core_run(tree, contradiction):
    assert _core_latest(tree["root"]) == tree["base"]
    feeds = DataFeedRegistry(odir=str(toy_world.run_tree(tree["root"])["feed"]))
    feeds.load_index()
    assert feeds.latest_by_label("customs").run_id \
        == toy.ToyRun(tree["root"]).feed_run_ids(tree["base"]["imp"])["customs"]


# =============================================================================
# fix_input: the counterfactual chain of chapter 07
# =============================================================================

@pytest.fixture(scope="module")
def fixed(tree):
    return toy_ext.fix_input(tree["run"])


def test_the_planted_error_spreads_over_its_year_and_no_further(tree, fixed):
    run, ids = tree["run"], fixed["runs"]
    em = run.acc.edge_meta
    a = {name: toy_score.astar_vector(r, i)
         for name, r, i in (("error", run, tree["base"]["opt"]),
                            ("fixed", run.variant(toy_score.FIXED_LABEL), ids["opt"]))}
    moved = np.abs(a["error"] - a["fixed"])
    year = toy_world.reveal()["time"]
    assert moved[(em["time"] != year).to_numpy()].max() < 1e-6    # one QP per year
    assert moved[(em["time"] == year).to_numpy()].max() > 1e-3
    assert _core_latest(tree["root"]) == tree["base"]


def test_the_error_free_chain_is_a_little_closer_to_the_truth_upstream_of_the_leg(fixed):
    t = fixed["table"]
    assert list(t.columns) == ["prior/truth", "a*/truth", "a*/truth, fixed", "moved (pp)"]
    assert t.loc["Concentrate → Smelting", "prior/truth"] > 100          # the leg ×1000
    upstream = t.loc[["Deposit → Mining", "Milling → Concentrate", "Ore → Milling"]]
    assert (upstream["moved (pp)"] < 0).all()        # the error pulls a* down ...
    assert (upstream["moved (pp)"] > -1.0).all()     # ... by well under a percentage point
    # the dip below the prior is there without the error too
    assert (upstream["a*/truth, fixed"] < upstream["prior/truth"]).all()


def test_score_guess_says_no_guess_committed_and_names_the_source_of_the_error(tmp_path):
    assert "no guess committed" in toy_score.score_guess(tmp_path)
    planted = toy_world.reveal()["feed"]
    toy_score.check_4_2(tmp_path, planted)
    assert toy_score.score_guess(tmp_path).startswith("✓")
    other = next(f for f in toy_world.FEED_IDS if f != planted)
    toy_score.check_4_2(tmp_path, other)
    line = toy_score.score_guess(tmp_path)
    assert not line.startswith("✓") and planted in line and other in line


def test_check_7_1_explains_every_option_and_rejects_the_wrong_ones(tree, fixed):
    root = tree["root"]
    right = toy_score._ref_7_1(root)
    assert right == "a"
    assert toy_score.check_7_1(root, right).startswith("✓ 7.1")
    feedback = set()
    for option in "bc":
        with pytest.raises(AssertionError) as err:
            toy_score.check_7_1(root, option)
        feedback.add(str(err.value))
    assert len(feedback) == 2
    with pytest.raises(ValueError, match="'z'"):
        toy_score.check_7_1(root, "z")
    assert "not attempted" in toy_score.check_7_1("no/such/tree", ...)
    assert toy_score.solution("7.1").startswith("def _ref_7_1(")


# =============================================================================
# break_phantom
# =============================================================================

def test_stage_4_refuses_a_leg_larger_than_its_exporters_output(tree):
    out = toy_ext.break_phantom(tree["run"])
    row = out["table"].iloc[0]
    assert row["prior"] > row["output"]                 # the leg the exporter cannot make
    assert row["a_star"] < 0.10 * row["prior"]
    assert row["posterior_over_prior"] < 0.10
    # the refused leg's residual is several σ; the bound is well inside that
    assert row["z"] < -2.5
    assert _core_latest(tree["root"]) == tree["base"]


# =============================================================================
# break_tolerance
# =============================================================================

def test_the_gap_decides_where_the_solver_stops_on_the_toys_non_negativity_cone(tree):
    out = toy_ext.break_tolerance(tree["run"])
    s = out["summary"]
    assert s["iterations"][0] < s["iterations"][1]
    assert s["max_abs_diff"] > 1e-3                     # the loose solve is another point
    assert s["max_diff_over_sigma"] < 1                 # ... yet inside σ
    assert s["objective"][0] != s["objective"][1]
    assert len(out["table"]) == 6
    assert out["table"]["diff_over_sigma"].is_monotonic_decreasing
    assert out["runs"]["const"] == tree["base"]["const"]   # the base chain's const run
    assert _core_latest(tree["root"]) == tree["base"]


# =============================================================================
# repair_ghost
# =============================================================================

@pytest.fixture(scope="module")
def ghost(tree):
    return toy_ext.repair_ghost(tree["run"])


MINE_CHAIN = ["Deposit", "Mining", "Ore", "WasteRock", "Milling", "Tailings", "Concentrate"]


def test_the_base_chain_books_a_ghost_on_portua_s_mine_and_the_variant_none(tree, ghost):
    base = ghost["ghost"]
    assert list(base.index) == list(toy_world.YEARS)
    assert (base["base"] > 0.0).all() and base["base"].max() > 0.3     # kt Content
    assert (base["nomine"] == 0.0).all()
    vtree = toy_world.run_tree(ghost["root"])
    em = toy_world.load_acc(vtree).edge_meta
    for end in ("from", "to"):
        assert not (em[f"{end}_sector"].isin(MINE_CHAIN)
                    & (em[f"{end}_region"] == "Portua")).any()
    # the variant lives in a tree of its own: the core's structure is the core's
    core = toy_world.run_tree(tree["root"])
    assert not toy_world.is_nomine(core)
    assert toy_world.load_acc(core).n_edges == 420 and em.shape[0] == 330
    assert _core_latest(tree["root"]) == tree["base"]


def test_the_mass_of_the_ghost_goes_to_the_real_edges_of_portua_s_smelter(ghost):
    moved = ghost["moved"]
    assert list(moved.columns) == list(toy_world.YEARS)
    labels = moved.index.tolist()
    assert labels[0] == "Concentrate|Portua → Smelting|Portua (Content)"   # the ghost
    base = ghost["ghost"]
    # the ghost's concentrate leaves the smelter's inputs ...
    assert (moved.iloc[0] <= 0.0).all() and moved.iloc[0].min() < -0.3
    # ... and something real takes its place in the year of the largest ghost
    year = base["base"].idxmax()
    assert moved.loc[:, year].iloc[1:].abs().max() > 0.05


def test_the_repair_leaves_the_planted_leg_where_it_was(ghost):
    t = ghost["table"]
    assert list(t.index) == ["base", "nomine"]
    assert t["edges"].tolist() == [420, 330]
    assert t["planted_z"].iloc[0] == pytest.approx(t["planted_z"].iloc[1], abs=0.01)
    assert t["planted_z"].iloc[0] < -4.0
    assert (t["coverage"] > 0.9).all()
    assert abs(t["coverage"].iloc[1] - t["coverage"].iloc[0]) < 0.02


# =============================================================================
# The seams
# =============================================================================

def test_scrap_share_seed_writes_only_unset_scrap_legs_at_a_share_of_the_input(tree):
    acc = toy_world.load_acc(toy_world.run_tree(tree["root"]))
    em, content = acc.edge_meta, acc.valuation_roles.content
    f, sigma = np.full(acc.n_edges, np.nan), np.full(acc.n_edges, np.nan)
    conc = em[(em["from_sector"] == "Concentrate") & (em["to_sector"] == "Smelting")
              & (em["valuation"] == content) & (em["to_region"] == "Isla")
              & (em["time"] == "2003")]
    ids = conc["edge_id"].to_numpy()
    f[ids], sigma[ids] = [2.0, 1.0, 3.0], 0.1
    scrap = em[(em["from_sector"] == "Scrap") & (em["to_sector"] == "Smelting")
               & (em["valuation"] == content)]
    held = int(scrap["edge_id"].iloc[0])        # an edge already written must stay
    f[held] = 7.0
    seed = toy_ext.ScrapShareSeed(share=0.10, cv=0.5)
    seed.prepare(acc)
    log = run_imputer(seed, f, sigma, step=0, acc=acc)
    target = scrap[(scrap["to_region"] == "Isla") & (scrap["time"] == "2003")]["edge_id"]
    assert [e["edge_id"] for e in log] == list(target)
    assert f[target.iloc[0]] == pytest.approx(0.6)
    assert sigma[target.iloc[0]] == pytest.approx(0.3)
    assert f[held] == 7.0
    assert np.isnan(f[em["valuation"] == toy_world.GROSS]).all()


def test_net_stock_row_is_one_soft_row_per_region_and_year(tree):
    acc = toy_world.load_acc(toy_world.run_tree(tree["root"]))
    block = toy_ext.NetStockRow(sigma=0.1).build(acc)
    n_rows = len(toy_world.REGIONS) * len(toy_world.YEARS)
    assert block.G_rows.shape == (n_rows, acc.n_edges)
    assert (block.G_rows.sum(axis=1) == 1).all() and not block.row_meta["is_hard"].any()
    assert (block.sigma_c == 0.1).all() and (block.c == 0.0).all()
    hit = np.asarray(block.G_rows.indices)
    assert set(acc.edge_meta.loc[hit, "to_sector"]) == {"Stock"}
    assert set(acc.edge_meta.loc[hit, "valuation"]) == {toy_world.CONTENT}


def test_the_three_seams_run_through_stages_2_to_4(tree):
    out = toy_ext.run_seams(tree["run"])
    runs, root = out["runs"], tree["root"]
    tree_ = toy_world.run_tree(root)
    assert out["n_seeded"] == len(toy_world.BUREAU_GAPS)   # scrap legs the Bureau skipped
    feeds = DataFeedRegistry(odir=str(tree_["feed"]))
    feeds.load_index()
    hit = np.flatnonzero(feeds.load_result(runs["feed"]["ministry"])["F_root"])
    em = toy_world.load_acc(tree_).edge_meta.loc[hit]
    # the Ministry covers exactly the two region-years the Bureau did not publish
    assert set(zip(em["from_region"], em["time"])) == set(toy_world.BUREAU_GAPS)
    assert len(hit) == len(toy_world.BUREAU_GAPS)
    meta = ConstraintRunRegistry(str(tree_["const"])).load(runs["const"]).row_meta
    assert int((meta["variant"] == "netstock").sum()) \
        == len(toy_world.REGIONS) * len(toy_world.YEARS)
    sidecar = OptimRunRegistry(str(toy_world.run_tree(root)["opt"])
                               ).load_sidecar(runs["opt"])
    assert sidecar["label"] == "toy_seams"
    assert _core_latest(root) == tree["base"]


def test_each_seam_example_is_under_25_lines_of_code():
    for seam in (toy_ext.ScrapShareSeed, toy_ext.NetStockRow, toy_ext.fourth_feed):
        node = ast.parse(textwrap.dedent(inspect.getsource(seam))).body[0]
        doc = node.body[0]
        body = node.body[1:] if isinstance(doc, ast.Expr) \
            and isinstance(doc.value, ast.Constant) else node.body
        lines = {n for b in body for n in range(b.lineno, b.end_lineno + 1)}
        assert len(lines) < 25, (seam.__name__, len(lines))


def test_the_ministry_table_is_a_registered_feed_of_the_bureaus_pedigree(tmp_path):
    folder = toy_ext.write_ministry(tmp_path)
    assert sorted(p.name for p in folder.iterdir()) == ["conc.xlsx", "meta.xlsx",
                                                        "values.csv"]
    table = pd.read_csv(folder / "values.csv", dtype={"Year": str})
    assert list(zip(table["Region"], table["Year"])) == list(toy_world.BUREAU_GAPS)
    assert (table["Unit"] == toy_world.BUREAU_UNIT).all()
    assert "_truth" not in table.columns
    truth = toy_world.truth(toy_world.SEED).set_index(toy_world.EDGE_KEY)["value"]
    expected = np.array([truth.loc[(t, toy_world.CONTENT, "Smelting", r, "Metal", r)]
                         for r, t in toy_world.BUREAU_GAPS])
    cv  = toy_world.feed_metadata("bureau").to_pedigree_scores().total_cv()
    eps = np.random.default_rng([toy_world.SEED, 4]).standard_normal(len(expected))
    assert np.allclose(table["Value"], expected * (1 + cv * eps), rtol=1e-12)
    sheets = pd.read_excel(folder / "conc.xlsx", sheet_name=None, dtype=str)
    assert set(sheets) == {"sector_map", "region_map", "time_map", "valuation_map",
                           "var_map"}
    meta = pd.read_excel(folder / "meta.xlsx")
    assert meta.loc[meta["Meta_name"] == "Feed_name", "Value"].iloc[0] == "ministry"
    bureau = toy_world.feed_metadata("bureau")
    assert meta.loc[meta["Meta_name"] == "Reliability", "Value"].iloc[0] \
        == bureau.reliability


def test_check_9_1_explains_every_option_and_rejects_a_wrong_one():
    right = toy_score._ref_9_1()
    assert right == "c"                  # the engine refuses a row that links two years
    assert toy_score.check_9_1(right).startswith("✓ 9.1")
    feedback = set()
    for option in "ab":
        with pytest.raises(AssertionError) as err:
            toy_score.check_9_1(option)
        feedback.add(str(err.value))
    assert len(feedback) == 2
    with pytest.raises(ValueError, match="'z'"):
        toy_score.check_9_1("z")
    assert "not attempted" in toy_score.check_9_1(...)
    assert toy_score.solution("9.1").startswith("def _ref_9_1(")


def test_the_engine_refuses_a_row_that_links_two_years():
    """The fact behind exercise 9.1: its reference answer says no seam takes such a row."""
    import scipy.sparse as sp
    from pysuto.constraints.partition import partition_G_by_time
    G = sp.csr_matrix(np.array([[1.0, 1.0]]))
    meta = pd.DataFrame({"constraint_id": ["x"], "time": ["2001"]})
    edges = pd.DataFrame({"time": ["2001", "2002"]})
    with pytest.raises(ValueError):
        partition_G_by_time(G, meta, edges, ["2001", "2002"])
