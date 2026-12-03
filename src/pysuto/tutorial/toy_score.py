"""
toy_score.py
============
The toy case scored against its truth, and the tutorial's exercise hooks:
:func:`scoreboard` and :func:`soft_residuals` read the runs of a
:class:`~pysuto.tutorial.toy.ToyRun`; ``check_<chapter>_<n>`` and :func:`solution` take a
run tree (the notebooks' ``RUNS``). Tutorial-only: a case of your own has no ground truth.

A check computes the answer from the run tree, raises ``AssertionError`` on a wrong one
and returns a tick line for the notebook to show. ``solution`` returns the source of the
reference function, for the notebook to print.

Public API
----------
:func:`scoreboard` — the estimates of every stage scored against the truth
(:class:`pysuto.diag.truth.TruthDiag`); :func:`soft_residuals` — the solver's soft terms
as z-scores; :func:`global_vector` — a year-local attribute scattered onto the edge ids;
:func:`read_guess` — the source the reader committed to in exercise 4.2.
"""

from __future__ import annotations

import functools
import inspect
import json
import os
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from pysuto._conditioning import condition_prior, condition_sigma_c
from pysuto import acc_store
from pysuto.conc import WeightMatrix
from pysuto.diag.truth import TruthDiag, prior_z
from pysuto.logging import get_logger
from pysuto.registry import (
    ConstraintRunRegistry,
    DataFeedRegistry,
    ImputationRunRegistry,
    OptimRunRegistry,
    PsutRunRegistry,
    UncPropRunRegistry,
)

from pysuto.tutorial.toy import ALPHA, ToyRun, latest_run_id, upstream_run_id
from pysuto.tutorial.toy_world import (
    ACC_ID, CONTENT, ENTITY, FEED_IDS, UNITS, edge_id, is_coproduct, load_acc, planted_edge_id,
    run_tree, truth, truth_vector, world_totals)

_log = get_logger("pysuto.tutorial.toy_score")

PathLike = Union[str, os.PathLike]


# =============================================================================
# Scoring against the truth
# =============================================================================

def global_vector(per_t: dict, attr: str, n_edges: int) -> np.ndarray:
    """Scatter a year-local attribute of every period onto the global edge ids.

    Parameters
    ----------
    per_t : dict
        Period to result, each with ``cols_t`` (the period's global edge ids).
    attr : str
        The result attribute to scatter, one value per ``cols_t`` entry.
    n_edges : int
        The length of the global vector.

    Returns
    -------
    numpy.ndarray
        ``float64``; NaN on an edge no period covers.
    """
    out = np.full(n_edges, np.nan)
    for res in per_t.values():
        out[np.asarray(res.cols_t)] = np.asarray(getattr(res, attr), dtype=float)
    return out


def soft_residuals(run: ToyRun, opt_run_id: Optional[str] = None) -> pd.DataFrame:
    """Every soft term of the solved QP of ``run`` as a z-score, largest ``|z|`` first.

    An edge's prior term is :func:`pysuto.diag.truth.prior_z`, ``(a* − a_prior) / σ_a``
    with σ_a conditioned as the solver conditions it; a soft row's (``~is_hard``) is
    ``(G·a* − c) / σ_c``.

    Parameters
    ----------
    run : ToyRun
        The chain whose solved QP is read.
    opt_run_id : str, optional
        The opt run; the latest one of ``run`` when ``None``.

    Returns
    -------
    pandas.DataFrame
        Columns ``kind`` (``"edge"`` / ``"row"``), ``edge_id`` (nullable ``Int64``, an
        edge's), ``constraint_id`` (``str``, a row's), ``time``, ``z``.
    """
    opt    = OptimRunRegistry(str(run.tree["opt"]))
    opt_run_id = opt_run_id or run.latest("opt")
    const  = run.const_of(opt_run_id)
    _, sigma_a = condition_prior(const.a_prior_global, const.sigma_a)
    soft   = ~const.row_meta["is_hard"].to_numpy().astype(bool)
    cids   = const.row_meta["constraint_id"].to_numpy()
    frames = []
    for t, res in opt.load(opt_run_id).items():
        cols, rows = np.asarray(res.cols_t), np.asarray(res.rows_t)
        frames.append(pd.DataFrame({
            "kind": "edge", "edge_id": pd.array(cols, dtype="Int64"),
            "constraint_id": None, "time": t,
            "z": prior_z(res.F_opt, res.a_prior, sigma_a[cols])}))
        sc = condition_sigma_c(np.asarray(const.timestep_data[t]["sigma_c"])[rows])
        keep = soft[rows]
        frames.append(pd.DataFrame({
            "kind": "row", "edge_id": pd.array([pd.NA] * int(keep.sum()), dtype="Int64"),
            "constraint_id": cids[rows][keep], "time": t,
            "z": (res.residuals / sc)[keep]}))
    out = pd.concat(frames, ignore_index=True)
    return out.iloc[np.argsort(-np.abs(out["z"].to_numpy()), kind="stable")
                    ].reset_index(drop=True)


def _recorded_seed(tree: dict, imp_run_id: str) -> int:
    """The one seed the feed runs upstream of ``imp_run_id`` were drawn with."""
    feeds = DataFeedRegistry(odir=str(tree["feed"]))
    feeds.load_index()
    upstream = ImputationRunRegistry(str(tree["imp"])).load_sidecar(imp_run_id)
    seeds = {feeds.load_sidecar(rid).get("stage_config", {}).get("seed")
             for rid in upstream_run_id(upstream, "feed_run_ids")}
    if len(seeds) != 1 or None in seeds:
        raise ValueError(f"the feed runs upstream of {imp_run_id} record seeds {seeds}, "
                         f"not one seed")
    return int(seeds.pop())


def scoreboard(run: ToyRun, run_ids: dict, seed: Optional[int] = None) -> TruthDiag:
    """Score every stage's estimate of the edges of ``run`` against the ground truth.

    The truth is drawn with the seed the feed runs recorded; an explicit ``seed`` that
    differs raises. The estimates are ``feed`` (the feeds' root values), ``aggregate``
    (the aggregation, before imputation), ``prior`` (after imputation) and
    ``reconciled`` (``a*``); the posterior σ comes from the uncprop run and the prior σ
    is the one the QP used.

    Parameters
    ----------
    run : ToyRun
        The chain to score.
    run_ids : dict
        The ``imp``, ``opt`` and ``uncprop`` run ids.
    seed : int, optional
        The seed of the truth; the one the feed runs recorded when ``None``.

    Returns
    -------
    TruthDiag
        The scored estimates.

    Raises
    ------
    ValueError
        If ``seed`` differs from the recorded one.
    """
    tree     = run.tree
    recorded = _recorded_seed(tree, run_ids["imp"])
    if seed is not None and seed != recorded:
        raise ValueError(f"scoreboard: seed={seed}, but the run tree's feeds were drawn "
                         f"with seed {recorded}")
    acc   = run.acc
    agg   = ImputationRunRegistry(str(tree["imp"])).load(run_ids["imp"])
    opt   = OptimRunRegistry(str(tree["opt"]))
    const = run.const_of(run_ids["opt"])
    post  = UncPropRunRegistry(str(tree["uncprop"])).load(run_ids["uncprop"])
    a_prior, sigma_prior = condition_prior(const.a_prior_global, const.sigma_a)

    observed = np.isfinite(agg.F)
    feed     = np.where(observed.any(axis=0),
                        np.nansum(np.where(observed, agg.F, 0.0), axis=0)
                        / np.maximum(observed.sum(axis=0), 1), np.nan)
    estimates = {
        "feed":       feed,
        "aggregate":  np.where(agg.coverage, agg.f_agg, np.nan),
        "prior":      a_prior,
        "reconciled": global_vector(opt.load(run_ids["opt"]), "F_opt", acc.n_edges),
    }
    return TruthDiag(
        estimates,
        truth_vector(truth(recorded, is_coproduct(tree)), acc),
        global_vector(post.per_timestep, "sigma_a_star", acc.n_edges),
        acc.edge_meta,
        sigma_prior = sigma_prior,
        planted     = [planted_edge_id(acc)],
        alpha       = ALPHA,
        units       = UNITS,
        label       = run.label,
    )


# =============================================================================
# Exercise hooks (#60): check_<chapter>_<n> and solution("<chapter>.<n>")
# =============================================================================
# A check computes the answer from the run tree, raises AssertionError on a wrong one
# and returns a tick line for the notebook to show. ``solution`` returns the source of
# the reference function, for the notebook to print.

def _skeleton_aware(check):
    """Make ``check_<chapter>_<n>`` accept the exercise skeleton: when any argument,
    positional or keyword, is ``...``, the reader has not filled it in, and the check
    returns a "not attempted" line, raising nothing, so *Run All* and the shipped
    outputs stay clean. One ``...`` among several arguments counts as not attempted."""
    key = ".".join(check.__name__.split("_")[1:])

    @functools.wraps(check)
    def wrapper(*args, **kwargs):
        if any(a is ... for a in (*args, *kwargs.values())):
            return (f"· {key}  not attempted: replace the `...` with your answer and "
                    f"run the cell again")
        return check(*args, **kwargs)
    return wrapper


def assert_close(given, expected, what: str, rtol: float = 1e-6,
                 atol: float = 1e-9) -> None:
    """Raise ``AssertionError`` unless ``given`` is within ``rtol`` and ``atol`` of
    ``expected``; ``what`` names the quantity in the message."""
    if not np.allclose(np.asarray(given, dtype=float), np.asarray(expected, dtype=float),
                       rtol=rtol, atol=atol):
        raise AssertionError(f"{what}: expected {expected!r}, got {given!r}")


def _ref_0_1(sector="Smelting", year="2003", valuation=CONTENT) -> tuple:
    """Σ inflow and Σ outflow of one node at world level, from :func:`world_totals`."""
    if ENTITY.get(sector) not in ("Process", "Flow") or sector == "Mining":
        raise ValueError(f"{sector!r} is not a node whose world balance closes: pick a "
                         f"Process or Flow sector other than 'Mining' (its WasteRock "
                         f"satellite is outside the balance, ADR 0038)")
    wt   = world_totals()
    rows = wt[(wt["time"] == year) & (wt["valuation"] == valuation)]
    return (float(rows.loc[rows["to_sector"] == sector, "value"].sum()),
            float(rows.loc[rows["from_sector"] == sector, "value"].sum()))


@_skeleton_aware
def check_0_1(inflow: float, outflow: float, sector: str = "Smelting",
              year: str = "2003", valuation: str = CONTENT) -> str:
    """Exercise 0.1: Σ inflow and Σ outflow of one node, summed over the three regions,
    read off :func:`world_totals` and closed by hand.

    The check is at world level on purpose: a region's balance would unseal the truth,
    which chapters 00-06 never read (:func:`reveal`, chapter 07). It reads no run tree.
    """
    expected = _ref_0_1(sector, year, valuation)
    assert_close((inflow, outflow), expected, f"(inflow, outflow) of {sector} {year}")
    assert_close(expected[0], expected[1], "inflow and outflow of one node", rtol=0.0,
           atol=1e-9)
    return (f"✓ 0.1  {sector}, world, {year}: in {expected[0]:.4f} = out "
            f"{expected[1]:.4f} {UNITS[valuation]}")


def _ref_1_1(run_root, region="Portua", year="2003") -> float:
    """CV of the Bureau's refined-output edge, by hand: two series pooled on one edge."""
    acc   = acc_store.load(ACC_ID, storage_dir=str(run_tree(run_root)["acc"]))
    feeds = DataFeedRegistry(odir=str(run_tree(run_root)["feed"]))
    feeds.load_index()
    W     = feeds.load_feed("bureau", WeightMatrix, acc).weight_matrix
    F_src = np.load(Path(feeds.resolve("bureau").run_dir) / "F_src.npy")
    cv    = feeds.load_metadata("bureau").to_pedigree_scores().total_cv()
    edge  = edge_id(acc, "Smelting", region, "Metal", region, year, CONTENT)
    part  = np.abs(W[:, edge].toarray().ravel() * F_src)    # each series' contribution
    omega = part[part > 0] / part.sum()                     # its value share
    return float(cv * (omega ** 1.3).sum() ** (1 / 1.3))   # Eq. (1), p = 1.3


@_skeleton_aware
def check_1_1(run_root: PathLike, cv: float, region: str = "Portua",
              year: str = "2003") -> str:
    """Exercise 1.1: the CV of the refined-output edge of ``region`` in ``year``."""
    acc   = load_acc(run_tree(run_root))
    feeds = DataFeedRegistry(odir=str(run_tree(run_root)["feed"]))
    feeds.load_index()
    edge     = edge_id(acc, "Smelting", region, "Metal", region, year, CONTENT)
    expected = float(feeds.load_result("bureau")["cv_root"][edge])
    assert_close(cv, expected, f"CV of Smelting → Metal, {region} {year}")
    return f"✓ 1.1  the fan-in CV is {expected:.4f}, below the Bureau's own CV"


def _ref_2_1(run_root) -> set:
    """The region-years the time imputer filled, read off the imputation log."""
    acc = acc_store.load(ACC_ID, storage_dir=str(run_tree(run_root)["acc"]))
    imp = ImputationRunRegistry(storage_dir=str(run_tree(run_root)["imp"]))
    log = imp.load(latest_run_id(imp)).imputation_log.as_dataframe()
    filled = log.loc[log["imputer_id"] == "time_interp", "edge_id"].astype(int)
    em = acc.edge_meta.set_index("edge_id").loc[filled]
    return set(zip(em["from_region"], em["time"]))


@_skeleton_aware
def check_2_1(run_root: PathLike, region_years) -> str:
    """Exercise 2.1: the ``(region, year)`` pairs the time imputer filled."""
    expected = _ref_2_1(run_root)
    given    = {(str(r), str(t)) for r, t in region_years}
    if given != expected:
        raise AssertionError(f"time-imputed region-years: expected {sorted(expected)}, "
                             f"got {sorted(given)}")
    return f"✓ 2.1  the time imputer filled {sorted(expected)}"


def _ref_3_1(run_root, year="2003") -> tuple:
    """Hard and soft rows of one year, counted from row_meta."""
    const = ConstraintRunRegistry(str(run_tree(run_root)["const"]))
    rm    = const.load(latest_run_id(const)).row_meta
    hard  = rm.loc[rm["time"].astype(str) == year, "is_hard"].astype(bool)
    return int(hard.sum()), int((~hard).sum())


@_skeleton_aware
def check_3_1(run_root: PathLike, n_hard: int, n_soft: int, year: str = "2003") -> str:
    """Exercise 3.1: how many hard and how many soft rows ``year`` has."""
    expected = _ref_3_1(run_root, year)
    if (int(n_hard), int(n_soft)) != expected:
        raise AssertionError(f"rows of {year} (hard, soft): expected {expected}, got "
                             f"{(n_hard, n_soft)}")
    return f"✓ 3.1  {year} has {expected[0]} hard and {expected[1]} soft rows"


def _ref_4_1(run_root, constraint_id) -> float:
    """One soft row's z, recomputed: (G·a* − c) / σ_c in its own year."""
    const_reg = ConstraintRunRegistry(str(run_tree(run_root)["const"]))
    opt_reg   = OptimRunRegistry(str(run_tree(run_root)["opt"]))
    const  = const_reg.load(latest_run_id(const_reg))
    ids    = const.row_meta["constraint_id"].to_numpy()
    row    = int(np.flatnonzero(ids == constraint_id)[0])
    year   = str(const.row_meta["time"].iloc[row])
    res    = opt_reg.load(latest_run_id(opt_reg))[year]
    a_star = np.zeros(const.G.shape[1])
    a_star[res.cols_t] = res.F_opt
    c, sigma_c = (const.timestep_data[year][k][row] for k in ("c", "sigma_c"))
    return float((const.G[row] @ a_star - c)[0] / sigma_c)


@_skeleton_aware
def check_4_1(run_root: PathLike, constraint_id: str, z: float) -> str:
    """Exercise 4.1: the z-score of the soft row ``constraint_id``."""
    rows = soft_residuals(ToyRun(run_root))
    hit  = rows[rows["constraint_id"] == constraint_id]
    if len(hit) != 1:
        raise AssertionError(f"{constraint_id!r} is not one soft row of the opt run")
    expected = float(hit["z"].iloc[0])
    assert_close(z, expected, f"z of {constraint_id}", rtol=1e-6, atol=1e-6)
    return f"✓ 4.1  z = {expected:+.3f}"


# Exercise 4.2 is the commit point of the detective story: the reader names the source
# that carries the deliberate error and the check keeps the guess in the run tree, for
# chapter 07 to score. Nothing before chapter 07 reads the answer key.
GUESS_FILE = "guess.json"


def _ref_4_2() -> tuple:
    """The sources a guess may name: the three feeds. No answer is known before the
    ground truth is unsealed in chapter 07."""
    return tuple(FEED_IDS)


def read_guess(run_root: PathLike) -> Optional[str]:
    """Return the source the reader committed to in exercise 4.2, or ``None``.

    Parameters
    ----------
    run_root : str or path-like
        The run tree (the notebooks' ``RUNS``).

    Returns
    -------
    str or None
        The guessed source id; ``None`` while the reader has made no guess.
    """
    path = Path(run_root) / GUESS_FILE
    if not path.exists():
        return None
    return str(json.loads(path.read_text(encoding="utf-8"))["guess"])


@_skeleton_aware
def check_4_2(run_root: PathLike, guess: str) -> str:
    """Exercise 4.2: keep the reader's guess of the source with the planted error.

    The guess goes to ``<run_root>/guess.json``, replacing an earlier one. An unknown
    source raises :class:`ValueError` and keeps the earlier guess.
    """
    if guess not in _ref_4_2():
        raise ValueError(f"{guess!r} is not a source: pick one of {list(_ref_4_2())}")
    (Path(run_root) / GUESS_FILE).write_text(
        json.dumps({"chapter": 4, "guess": guess}) + "\n", encoding="utf-8")
    return (f"✓ 4.2  your guess, {guess!r}, is kept in {GUESS_FILE}; chapter 07 scores it")


def _ref_5_1(run_root) -> float:
    """The largest posterior-over-prior σ ratio of any edge (it never exceeds 1)."""
    const = ConstraintRunRegistry(str(run_tree(run_root)["const"]))
    post  = UncPropRunRegistry(str(run_tree(run_root)["uncprop"]))
    run   = const.load(latest_run_id(const))
    _, sigma_a = condition_prior(run.a_prior_global, run.sigma_a)
    ratios = [ts.sigma_a_star / sigma_a[ts.cols_t]
              for ts in post.load(latest_run_id(post)).per_timestep.values()]
    return float(np.max(np.concatenate(ratios)))


@_skeleton_aware
def check_5_1(run_root: PathLike, max_ratio: float) -> str:
    """Exercise 5.1: the largest ``σ_a* / σ_a`` over every edge and year."""
    expected = _ref_5_1(run_root)
    assert_close(max_ratio, expected, "max σ_a*/σ_a")
    if expected > 1.0 + 1e-9:
        raise AssertionError(f"a posterior σ exceeds its prior σ (ratio {expected:.6f})")
    return f"✓ 5.1  max σ_a*/σ_a = {expected:.4f} ≤ 1"


# Exercise 5.2 is multiple choice: an edge with a huge prior σ ends with a posterior σ of
# 0, and the reader says why. The edge is held at its lower bound, so Stage 5 pins it.
_EDGE_5_2 = ("Concentrate", "Portua", "Smelting", "Portua", "2003", CONTENT)
_OPTIONS_5_2 = {
    "a": "A source reports this edge exactly. No source reports it: its prior σ is "
         "the widest of the table, which is the σ of an edge with no data.",
    "b": "Its non-negativity row is active. a* sits at the lower bound 0, and Stage 5 "
         "treats an edge held at its bound as known, so its σ_a* is 0.",
    "c": "The balances alone fix its value. A balance that fixes an edge also gives σ 0, "
         "but then a* is whatever the balances dictate. Here a* is the bound itself.",
}


def _ref_5_2(run_root) -> str:
    """The option for a posterior σ of 0 on an edge whose prior σ is the widest: the
    edge is pinned by its lower bound (``bound_active``), so the answer is ``"b"``."""
    tree = run_tree(run_root)
    acc  = load_acc(tree)
    reg  = UncPropRunRegistry(str(tree["uncprop"]))
    post = reg.load(latest_run_id(reg))
    edge = edge_id(acc, *_EDGE_5_2)
    ts   = post.per_timestep[_EDGE_5_2[4]]
    k    = int(np.flatnonzero(np.asarray(ts.cols_t) == edge)[0])
    if not (bool(ts.bound_active[k]) and ts.sigma_a_star[k] == 0.0):
        raise AssertionError("the edge of exercise 5.2 is not held at its lower bound")
    return "b"


@_skeleton_aware
def check_5_2(run_root: PathLike, answer: str) -> str:
    """Exercise 5.2 (multiple choice): why a posterior σ is 0 on a no-data edge."""
    if answer not in _OPTIONS_5_2:
        raise ValueError(f"{answer!r} is not an option: pick one of "
                         f"{sorted(_OPTIONS_5_2)}")
    if answer != _ref_5_2(run_root):
        raise AssertionError(f"option {answer!r} is not it. {_OPTIONS_5_2[answer]}")
    return f"✓ 5.2  option {answer!r}. {_OPTIONS_5_2[answer]}"


def _ref_6_1(run_root, region="Portua", sector="Metal", year="2005",
             valuation=CONTENT) -> tuple:
    """Σ supply into and Σ use out of one commodity node, from the PSUT table."""
    reg   = PsutRunRegistry(str(run_tree(run_root)["psut"]))
    table = reg.load(latest_run_id(reg)).table
    rows  = table[(table["period"] == year) & (table["valuation"] == valuation)]
    into  = (rows["to_region"] == region) & (rows["to_sector"] == sector)
    outof = (rows["from_region"] == region) & (rows["from_sector"] == sector)
    return float(rows.loc[into, "val"].sum()), float(rows.loc[outof, "val"].sum())


@_skeleton_aware
def check_6_1(run_root: PathLike, supply: float, use: float, region: str = "Portua",
              sector: str = "Metal", year: str = "2005",
              valuation: str = CONTENT) -> str:
    """Exercise 6.1: Σ supply into and Σ use out of a commodity (``Flow``) node."""
    if ENTITY.get(sector) != "Flow":
        raise ValueError(f"{sector!r} is not a commodity (Flow) sector of the toy")
    expected = _ref_6_1(run_root, region, sector, year, valuation)
    assert_close((supply, use), expected, f"(supply, use) of {sector}[{region}] {year}")
    assert_close(expected[0], expected[1], "supply and use of one node", rtol=0.0,
                 atol=1e-8)
    return (f"✓ 6.1  {sector}[{region}] {year}: supply {expected[0]:.4f} = use "
            f"{expected[1]:.4f} {UNITS[valuation]}")


# Exercise 0.2 is multiple choice (the style sheet's interpret form): two sources, one
# flow, and the reader says which source the reconciled value follows.
_SOURCES_0_2 = ((100.0, 5.0), (110.0, 22.0))        # (value, σ) of the two sources
_OPTIONS_0_2 = {
    "a": "The midpoint, 105. That is the plain average; it gives both sources the same "
         "weight, and the σ say they deserve different weights.",
    "b": "Close to 100. The weight of a source is 1/σ², and the first source's σ is "
         "4.4 times smaller, so its weight is about 19 times larger.",
    "c": "Close to 110. The larger value does not pull harder; the weight depends on "
         "σ, and 110 comes with the larger σ.",
}


def _ref_0_2() -> str:
    """The option for the inverse-variance value of two sources: it lies nearer the
    source with the smaller σ (100.5, not the midpoint 105)."""
    weights = [1.0 / s ** 2 for _, s in _SOURCES_0_2]
    pooled  = sum(w * v for w, (v, _) in zip(weights, _SOURCES_0_2)) / sum(weights)
    mid     = sum(v for v, _ in _SOURCES_0_2) / 2
    return "b" if abs(pooled - _SOURCES_0_2[0][0]) < abs(pooled - mid) else "c"


@_skeleton_aware
def check_0_2(answer: str) -> str:
    """Exercise 0.2 (multiple choice): which value the reconciled flow follows."""
    if answer not in _OPTIONS_0_2:
        raise ValueError(f"{answer!r} is not an option: pick one of "
                         f"{sorted(_OPTIONS_0_2)}")
    if answer != _ref_0_2():
        raise AssertionError(f"option {answer!r} is not it. {_OPTIONS_0_2[answer]}")
    return f"✓ 0.2  option {answer!r}. {_OPTIONS_0_2[answer]}"


# Exercise 6.2 is multiple choice: the output multiplier of Mining is exactly 1, and the
# reader says why. Mining buys from no process, so its column of A is zero.
_OPTIONS_6_2 = {
    "a": "Mining is the most efficient process of the world. Efficiency is not in the "
         "multiplier: it counts how much output every process makes for one unit of "
         "final demand.",
    "b": "Nothing sits upstream of Mining. Its input is extraction from the deposit, "
         "which is not a process, so its column of A is zero and one unit of Mining "
         "output needs one unit of Mining output and nothing more.",
    "c": "Mining supplies final demand directly. Its output goes to Milling, not to "
         "final demand: the multiplier is 1 because Mining needs no other process.",
}


def _ref_6_2(run_root, year="2005") -> str:
    """The option for the output multiplier of Mining in the world PIOT: its column of
    ``A`` is zero and its multiplier is 1, so the answer is ``"b"``."""
    reg   = PsutRunRegistry(str(run_tree(run_root)["psut"]))
    piot  = reg.load(latest_run_id(reg)).aggregate(region="World").to_piot(
        "market_share", level="L")
    col   = piot.A(year).xs("Mining", axis=1, level="process")
    mult  = piot.multipliers(year).xs("Mining", level="process")
    if not (np.allclose(col.to_numpy(), 0.0) and np.allclose(mult.to_numpy(), 1.0)):
        raise AssertionError("Mining of the toy world has an upstream process")
    return "b"


@_skeleton_aware
def check_6_2(run_root: PathLike, answer: str) -> str:
    """Exercise 6.2 (multiple choice): why the output multiplier of Mining is 1."""
    if answer not in _OPTIONS_6_2:
        raise ValueError(f"{answer!r} is not an option: pick one of "
                         f"{sorted(_OPTIONS_6_2)}")
    if answer != _ref_6_2(run_root):
        raise AssertionError(f"option {answer!r} is not it. {_OPTIONS_6_2[answer]}")
    return f"✓ 6.2  option {answer!r}. {_OPTIONS_6_2[answer]}"


_REFERENCES = {"0.1": _ref_0_1, "0.2": _ref_0_2, "1.1": _ref_1_1, "2.1": _ref_2_1,
               "3.1": _ref_3_1, "4.1": _ref_4_1, "4.2": _ref_4_2, "5.1": _ref_5_1,
               "5.2": _ref_5_2, "6.1": _ref_6_1, "6.2": _ref_6_2}


def solution(key: str) -> str:
    """Return the source of an exercise's reference function, for the notebook to print.

    Parameters
    ----------
    key : str
        The exercise, ``"0.1"`` … ``"6.2"``.

    Returns
    -------
    str
        The source text of the reference function.

    Raises
    ------
    KeyError
        If no exercise has the key.
    """
    if key not in _REFERENCES:
        raise KeyError(f"no exercise {key!r}; known: {sorted(_REFERENCES)}")
    return inspect.getsource(_REFERENCES[key])
