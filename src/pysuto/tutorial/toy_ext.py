"""
toy_ext.py
==========
The toy case's **extras** (#61): the code behind the notebooks ``08_break_it`` and
``09_bridge``. Nothing here belongs to the core toy chain; :mod:`pysuto.tutorial.toy` is
imported, never edited.

Break it
--------
Each ``break_*`` takes the :class:`~pysuto.tutorial.toy.ToyRun` of a finished toy chain
plus its knobs as arguments, runs the stages it must into the same tree under a
**registry label other than** ``"toy"`` (``ToyRun.latest`` selects by label, so an
experiment never becomes "the latest run" of the core chapters), and returns what it ran: the run ids, and a small
frame the notebook displays. The base chain's runs are reused wherever nothing changed.

:func:`break_contradiction`
    σ cannot repair a contradiction (ADR 0019, 0035). Copper's prior-anchored scale
    totals (``SumConstraintBuilder.from_mask_anchor``, 1 %, ADR 0006) restate the
    planted Customs leg's prior at 1 %; loosening the σ of the row it contradicts hides
    the residual and leaves the mass wrong; rebuilding the Customs feed without the
    planted error removes both.
:func:`break_phantom`
    A second Customs leg, larger than the exporter's whole output: Stage 4 refuses it.
:func:`break_tolerance`
    One year solved at two relative gaps (ADR 0039).

Repair it
---------
Two functions of the same pattern repair what a chapter showed.

:func:`fix_input`
    The Customs feed without the planted error, Stages 2–5 on it, compared with the core
    chain: how far the one bad datum spread (chapter 07).
:func:`repair_ghost`
    Portua's ghost flow removed through the system definition: a variant structure whose
    Portua lacks the mine chain, Stages 1–5 on it in a run tree of its own (chapter 08).

The bridge
----------
The three seams a user extends, each a few lines: :class:`ScrapShareSeed` (a
``BaseImputer``), :class:`NetStockRow` (a ``BaseConstraintBuilder``) and
:func:`fourth_feed` (a feed that Stage 1 reads from a table, through ``run_feed``;
:func:`write_ministry` writes the table). The posterior-propagator seam is described by
the notebook, not coded.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from pysuto._conditioning import condition_prior
from pysuto.tutorial import toy, toy_score, toy_world
from pysuto.clarabel_backend import ClarabelBackend
from pysuto.constraints import BaseConstraintBuilder, ConstraintBlock, anchors
from pysuto.constraints.naming import ROW_META_COLS, build_constraint_id
from pysuto.impute import BaseImputer
from pysuto.feedpipe import FeedSpec, run_feed
from pysuto.registry import ConstraintRunRegistry, ImputationRunRegistry, OptimRunRegistry
from pysuto.solver import Solver


# =============================================================================
# Plumbing: a labelled variant of the toy chain
# =============================================================================

def _with_builders(builders: Callable):
    """``toy.CASE`` with its Stage 3 builders replaced."""
    return dataclasses.replace(
        toy.CASE, const=dataclasses.replace(toy.CASE.const, builders=builders))


def base_ids(run: toy.ToyRun) -> dict:
    """The latest ``imp``, ``const``, ``opt`` and ``uncprop`` runs of ``run``'s label:
    the core chain the experiments start from."""
    return {stage: run.latest(stage) for stage in ("imp", "const", "opt", "uncprop")}


def _run_stages(run: toy.ToyRun, imp_run_id: str, uncprop: bool = False) -> dict:
    """Stages 3–4 (and 5 with ``uncprop``) of ``run`` from an imp run:
    ``{"imp", "const", "opt"[, "uncprop"]}``."""
    const = run.stage3(imp_run_id)
    opt   = run.stage4(const)
    ids   = {"imp": imp_run_id, "const": const, "opt": opt}
    if uncprop:
        ids["uncprop"] = run.stage5(opt)
    return ids


def _row_z(run: toy.ToyRun, opt_run_id: str, soft: pd.DataFrame, **match) -> float:
    """The signed z of the soft rows whose ``row_meta`` columns equal ``match`` (the
    largest ``|z|`` of them; ``row_meta``, never a parsed ``constraint_id``)."""
    meta = run.const_of(opt_run_id).row_meta
    keep = np.ones(len(meta), dtype=bool)
    for col, value in match.items():
        keep &= (meta[col] == value).to_numpy()
    z = soft[soft["constraint_id"].isin(set(meta.loc[keep, "constraint_id"]))]["z"]
    return float(z.iloc[z.abs().argmax()]) if len(z) else float("nan")


def _score(run: toy.ToyRun, ids: dict, seed: int = toy_world.SEED) -> dict:
    """What the experiments tabulate about one chain: the reconciled estimate against
    the truth (:func:`toy_score.scoreboard`) and the largest soft residual."""
    diag = toy_score.scoreboard(run, ids, seed)
    planted = toy_world.reveal()
    edge = toy_world.planted_edge_id(run.acc)
    rel  = diag.error_by_stage().loc["reconciled"]
    soft = toy_score.soft_residuals(run, ids["opt"])
    rows = soft[soft["kind"] == "row"]
    return {"planted_row_z": _row_z(run, ids["opt"], soft, variant="usetotout",
                                    sector=planted["from_sector"],
                                    region=planted["from_region"], time=planted["time"]),
            "top_row_z":      float(rows["z"].abs().max()),
            "top_row":        str(rows["constraint_id"].iloc[0]),
            "coverage":       diag.coverage(),
            "planted_a_star": float(diag.estimates["reconciled"][edge]),
            "planted_truth":  float(diag.truth[edge]),
            "median_rel_err": float(rel["median"]),
            "p90_rel_err":    float(rel["p90"]),
            "imp": ids["imp"], "opt": ids["opt"], "uncprop": ids["uncprop"]}


# =============================================================================
# Break it 1: a contradiction σ cannot repair
# =============================================================================

def _anchored_builders(row: Optional[tuple], row_cv: float, anchor_cv: float):
    """The toy's builders plus copper's supply/use scale totals at ``anchor_cv``, the
    row ``row = (sector_from, region_from, time)`` (both valuations) at ``row_cv``."""
    def builders(ctx) -> list:
        def resolver(key_map, edge_ids):
            hit = (key_map["sector_from"], key_map["region_from"], key_map["time"]) == row
            return row_cv if hit else None
        return toy.builders(ctx) + anchors.scale_total_anchors(
            ctx.acc, ctx.agg_result.f_agg, resolver, anchor_cv=anchor_cv,
            p=ctx.case.const.P_PROP)
    return builders


def break_contradiction(run: toy.ToyRun, row_cvs=(0.01, 0.1, 1.0, 10.0),
                        anchor_cv: float = 0.01, base: Optional[dict] = None, label: str = "toy_contradiction"
                        ) -> dict:
    """Restate the planted prior at ``anchor_cv`` and loosen the row it contradicts.

    The toy's builders gain copper's supply/use scale totals (``anchors.
    scale_total_anchors``, ``Σ edges = Σ prior`` at σ_c = ``anchor_cv·|c|``, ADR 0006),
    which restate the Customs leg planted by :func:`toy_world.reveal`
    (``Montara → Portua`` concentrate, 2003, ×1000) at ``anchor_cv``. For each ``row_cvs`` the σ of the row it
    contradicts, the use total of Montara's Concentrate flow in 2003, is set to that cv
    and Stages 3–5 run. A last chain keeps the anchors at ``anchor_cv`` everywhere and
    rebuilds the Customs feed *without* the planted error (``label + "_fixed"``).

    Returns
    -------
    dict
        ``{"table": DataFrame, "runs": {name: {stage: run_id}}}``; ``table`` has one row
        per variant (``base`` = the core chain, ``cv=<x>``, ``fixed``): the contradicted
        row's cv, the largest soft-row ``|z|``, the share of edges whose posterior
        interval holds the truth, the planted edge's ``a*`` against its truth and the
        median and p90 relative error of ``a*`` against the truth over all edges. The
        table is also written to ``<run root>/contradiction.csv``, which exercise 8.1's
        check reads.
    """
    base = base or base_ids(run)
    planted = toy_world.reveal()
    row  = (planted["from_sector"], planted["from_region"], planted["time"])
    rows, runs = [], {"base": dict(base)}
    rows.append({"variant": "base", "row_cv": np.nan, **_score(run, base)})

    def chain(name, imp_id, builders, tag):
        runs[name] = _run_stages(run.variant(f"{label}_{tag}", _with_builders(builders)),
                                 imp_id, uncprop=True)
        return runs[name]

    for cv in row_cvs:
        ids = chain(f"cv={cv:g}", base["imp"], _anchored_builders(row, cv, anchor_cv),
                    f"cv{cv:g}")
        rows.append({"variant": f"cv={cv:g}", "row_cv": cv, **_score(run, ids)})

    # The input fixed: the Customs feed without the planted error, aggregated with the
    # base chain's other two feeds.
    feeds = run.feed_run_ids(base["imp"])
    customs = toy_world.make_feeds(toy_world.truth(toy_world.SEED), toy_world.SEED,
                                   planted_factor=1.0)["customs"]
    feeds["customs"] = run.register_feed(customs, f"{label}_fixed_customs")
    fixed = run.variant(f"{label}_fixed", _with_builders(
        _anchored_builders(row, anchor_cv, anchor_cv)))
    runs["fixed"] = _run_stages(fixed, fixed.stage2(feeds), uncprop=True)
    runs["fixed"]["feed"] = feeds
    rows.append({"variant": "fixed", "row_cv": anchor_cv,
                 **_score(run, runs["fixed"])})
    table = pd.DataFrame(rows).set_index("variant")
    table.to_csv(Path(run.root) / toy_score.CONTRADICTION_FILE)
    return {"table": table, "runs": runs}


# =============================================================================
# Break it 2: a phantom leg, larger than its exporter's whole output
# =============================================================================

_PHANTOM_CODE = ("Isla", "Portua")      # the phantom leg's exporter and importer


def _edge_values(run: toy.ToyRun, opt_run_id: str, edge_id: int
                 ) -> "tuple[float, float, float]":
    """``(a_prior, a*, σ_prior)`` of one edge: the prior the QP started from, its
    solution and the conditioned prior σ the solver used."""
    const = run.const_of(opt_run_id)
    a_prior, sigma = condition_prior(const.a_prior_global, const.sigma_a)
    opt = OptimRunRegistry(str(run.tree["opt"]))
    a_star = toy_score.global_vector(opt.load(opt_run_id), "F_opt", a_prior.size)
    return float(a_prior[edge_id]), float(a_star[edge_id]), float(sigma[edge_id])


def break_phantom(run: toy.ToyRun, year: str = "2003", factor: float = 3.0,
                  base: Optional[dict] = None, label: str = "toy_phantom") -> dict:
    """Plant a second Customs leg, Isla → Portua concentrate, of ``factor`` times Isla's
    whole concentrate output in ``year``, and run Stages 2–4 on it.

    The leg is one more row of the Customs feed beside Isla's real one; Stage 2
    aggregates it into the prior, the mass balances of Isla's Concentrate flow and Isla's
    Milling process refuse it, and Stage 4 delivers the leg at a fraction of its prior.

    Returns
    -------
    dict
        ``{"table": one-row DataFrame, "runs": {stage: run_id}}``; ``table`` has the
        leg's ``output`` (Isla's concentrate output, truth), ``truth``, ``prior`` and
        ``a_star`` (kt, gross mass), ``posterior_over_prior`` and ``z``, the leg's
        edge-term z ``(a* − prior) / σ_prior`` (the conditioned prior σ the solver used).
    """
    base = base or base_ids(run)
    acc  = run.acc
    exporter, importer = _PHANTOM_CODE
    truth = toy_world.truth(toy_world.SEED)
    output = float(truth[(truth["time"] == year) & (truth["valuation"] == toy_world.GROSS)
                         & (truth["from_sector"] == "Milling")
                         & (truth["from_region"] == exporter)
                         & (truth["to_sector"] == "Concentrate")]["value"].iloc[0])
    leg = toy_world.edge_id(acc, "Concentrate", exporter, "Smelting", importer, year,
                      toy_world.GROSS)

    customs = toy_world.make_feeds(truth, toy_world.SEED)["customs"]
    row = pd.DataFrame([{"Year": year, "Process": "261790",
                         "Region": toy_world.CUSTOMS_CODE[exporter],
                         "Partner": toy_world.CUSTOMS_CODE[importer],
                         "Unit": "kt", "Value": factor * output}])
    customs.raw = pd.concat([customs.raw, row], ignore_index=True)

    feeds = run.feed_run_ids(base["imp"])
    feeds["customs"] = run.register_feed(customs, f"{label}_customs")
    exp  = run.variant(label)
    runs = _run_stages(exp, exp.stage2(feeds))
    prior, a_star, sigma = _edge_values(run, runs["opt"], leg)
    table = pd.DataFrame([{
        "leg": f"Concentrate[{exporter}] → Smelting[{importer}] {year} {toy_world.GROSS}",
        "output": output, "truth": float(toy_world.truth_vector(truth, acc)[leg]),
        "prior": prior, "a_star": a_star, "posterior_over_prior": a_star / prior,
        "z": (a_star - prior) / sigma}])
    return {"table": table, "runs": {"feed": feeds, **runs}}


# =============================================================================
# Break it 3: a loose solver tolerance
# =============================================================================

def _solve_year(run: toy.ToyRun, const_run_id: str, year: str, gap_rel: float):
    """One year of ``const_run_id`` solved at relative gap ``gap_rel``, the other
    tolerances those of :meth:`~pysuto.tutorial.toy.ToyRun.stage4`; nothing is persisted."""
    tree = run.tree
    backend = ClarabelBackend(
        tol_feas            = toy.TOL_FEAS,
        tol_gap_rel         = gap_rel,
        tol_gap_abs         = toy.TOL_GAP_ABS,
        reduced_tol_feas    = toy.REDUCED_TOL_FEAS,
        reduced_tol_gap_rel = gap_rel,
        reduced_tol_gap_abs = toy.REDUCED_TOL_GAP_ABS,
        max_iter            = toy.MAX_ITER)
    solver = Solver(backend, const_dir=str(tree["const"]), opt_dir=str(tree["opt"]),
                    acc_dir=str(tree["acc"]), verbose_first_solve=False,
                    prior_mode="cold", qp_variables=toy.QP_VARIABLES)
    return solver.solve_all(const_run_id, timesteps=[year],
                            feasibility_check="none")[year]


def break_tolerance(run: toy.ToyRun, year: str = "2003", gap_rel: float = 1e-3,
                    tight_gap_rel: float = 1e-6, top: int = 6,
                    base: Optional[dict] = None) -> dict:
    """Solve ``year`` at relative gap ``gap_rel`` and at ``tight_gap_rel`` (ADR 0039) and
    compare the two period slices edge by edge, against each edge's prior σ.

    The toy's Stage 3 carries copper's non-negativity rows (``FlowBoundsBuilder``, ADR
    0039), so Clarabel's interior-point iteration runs and the gap decides where it
    stops. Nothing is added to the base chain: its const run is solved twice.

    Returns
    -------
    dict
        ``{"table", "summary", "runs"}``. ``table`` holds the ``top`` edges by
        ``|Δ|/σ``: ``edge``, the two ``a`` values, ``diff``, ``sigma_prior`` and
        ``diff_over_sigma``; ``summary`` the iteration counts and objectives of both
        solves, ``max_abs_diff``, ``max_diff_over_sigma`` and ``n_over_sigma`` (edges
        differing by more than their σ); ``runs`` the const run solved.
    """
    base = base or base_ids(run)
    tree = run.tree
    const_id = base["const"]
    loose, tight = (_solve_year(run, const_id, year, g)
                    for g in (gap_rel, tight_gap_rel))
    const = ConstraintRunRegistry(str(tree["const"])).load(const_id)
    _, sigma = condition_prior(const.a_prior_global, const.sigma_a)
    cols  = np.asarray(loose.cols_t)
    diff  = np.abs(loose.F_opt - tight.F_opt)
    ratio = diff / sigma[cols]
    order = np.argsort(-ratio, kind="stable")[:top]
    table = pd.DataFrame({
        "edge":            toy_world.load_acc(tree).edge_meta.loc[cols[order]].apply(
            lambda r: f"{r.from_sector}[{r.from_region}] → {r.to_sector}[{r.to_region}]"
                      f" {r.valuation}", axis=1).to_numpy(),
        "a_loose":         loose.F_opt[order],
        "a_tight":         tight.F_opt[order],
        "diff":            diff[order],
        "sigma_prior":     sigma[cols][order],
        "diff_over_sigma": ratio[order]})
    summary = {"year": year, "gap_rel": gap_rel, "tight_gap_rel": tight_gap_rel,
               "iterations": (loose.iterations, tight.iterations),
               "objective": (loose.objective, tight.objective),
               "max_abs_diff": float(diff.max()),
               "max_diff_over_sigma": float(ratio.max()),
               "n_over_sigma": int((diff > sigma[cols]).sum())}
    return {"table": table, "summary": summary, "runs": {"const": const_id}}


# =============================================================================
# Repair it 1: the chain without the planted error
# =============================================================================

def fix_input(run: toy.ToyRun) -> dict:
    """Rebuild the Customs feed without the planted error and run Stages 2–5 on it.

    The chain has the toy's own builders and no scale totals. The reconciled flows of the
    two chains are compared in the planted year, category by category. The chain runs under
    the label ``toy_score.FIXED_LABEL``, so the core chain stays the latest one.

    Parameters
    ----------
    run : ToyRun
        The core chain, with Stages 1–5 run.

    Returns
    -------
    dict
        ``{"table": DataFrame, "runs": {stage: run_id}}``. ``table`` has one row per
        category of the planted year (content valuation): ``prior/truth`` and ``a*/truth``
        of the core chain, ``a*/truth, fixed`` of the chain without the error and
        ``moved (pp)``, the first ratio less the second in percentage points.
    """
    base  = base_ids(run)
    label = toy_score.FIXED_LABEL
    feeds = run.feed_run_ids(base["imp"])
    customs = toy_world.make_feeds(toy_world.truth(toy_world.SEED), toy_world.SEED,
                                   planted_factor=1.0)["customs"]
    feeds["customs"] = run.register_feed(customs, f"{label}_customs")
    fixed = run.variant(label)
    runs  = _run_stages(fixed, fixed.stage2(feeds), uncprop=True)
    year  = toy_world.reveal()["time"]
    ret   = {name: toy_score.scoreboard(r, ids).retention(toy_world.CONTENT
                                                          ).xs(year, level="year")
             for name, r, ids in (("error", run, base), ("fixed", fixed, runs))}
    table = pd.DataFrame({
        "prior/truth":     ret["error"]["prior/truth"],
        "a*/truth":        ret["error"]["a*/truth"],
        "a*/truth, fixed": ret["fixed"]["a*/truth"],
    }).dropna()
    table["moved (pp)"] = 100.0 * (table["a*/truth"] - table["a*/truth, fixed"])
    return {"table": table, "runs": {"feed": feeds, **runs}}


# =============================================================================
# Repair it 2: Portua's ghost flow, removed through the system definition
# =============================================================================

#: The no-mine variant as a case: the toy's declaration over the structure without
#: Portua's mine chain.
NOMINE_CASE = dataclasses.replace(
    toy.CASE,
    id     = "toy_nomine",
    acc_id = toy_world.ACC_ID_NOMINE,
    stage1 = lambda data_dir: toy.ToyRun(data_dir, NOMINE_CASE).stage1(nomine=True),
)

_GHOST_EDGE = ("Deposit", "Portua", "Mining", "Portua")   # the first edge of the ghost
# the edges at Portua's smelter that carry the ghost's mass, the ghost's own first
_SMELTER    = (("Concentrate", "Portua", "Smelting", "Portua"),
               ("Concentrate", "Montara", "Smelting", "Portua"),
               ("Concentrate", "Isla", "Smelting", "Portua"),
               ("Scrap", "Portua", "Smelting", "Portua"),
               ("Smelting", "Portua", "Metal", "Portua"))


def _by_edge(run: toy.ToyRun, values: np.ndarray) -> pd.Series:
    """``values``, one per edge of ``run``'s structure, indexed by the edge key."""
    em = run.acc.edge_meta
    return pd.Series(values, index=pd.MultiIndex.from_frame(em[toy_world.EDGE_KEY]))


def _astar_by_edge(run: toy.ToyRun, opt_run_id: str) -> pd.Series:
    """The reconciled value of every edge of ``run``, indexed by the edge key."""
    return _by_edge(run, toy_score.astar_vector(run, opt_run_id))


def _edge_at(a: pd.Series, edge: tuple) -> pd.Series:
    """The content value of ``edge`` in every year; 0.0 where the structure lacks it."""
    return pd.Series({t: float(a.get((t, toy_world.CONTENT) + edge, 0.0))
                      for t in toy_world.YEARS})


def _repair_row(run: toy.ToyRun, ids: dict, shared: pd.Index) -> dict:
    """What the repair table says about one chain: its edges, the content booked on the
    ghost's first edge, the planted leg's z and a*, and, over the ``shared`` edges, the
    coverage and the summed error of the content flows against the truth."""
    diag  = toy_score.scoreboard(run, ids)
    edge  = toy_world.planted_edge_id(run.acc)
    soft  = toy_score.soft_residuals(run, ids["opt"])
    a     = _astar_by_edge(run, ids["opt"])
    truth = _by_edge(run, diag.truth)
    content = shared[shared.get_level_values("valuation") == toy_world.CONTENT]
    return {"edges": run.acc.n_edges,
            "ghost": float(_edge_at(a, _GHOST_EDGE).sum()),
            "planted_z": float(soft.loc[soft["edge_id"] == edge, "z"].iloc[0]),
            "planted_a_star": float(diag.estimates["reconciled"][edge]),
            "coverage": float(_by_edge(run, diag.covered()).loc[shared].mean()),
            "error": float((a.loc[content] - truth.loc[content]).abs().sum())}


def repair_ghost(run: toy.ToyRun, base: Optional[dict] = None) -> dict:
    """Remove Portua's ghost flow through the system definition and run the chain on it.

    The variant's accounting structure lacks Portua's mine chain (``toy_world.
    NOMINE_ABSENT``), so no flow can be booked there. It runs Stages 1–5 in a run tree of
    its own, ``<run root>/nomine``, with the toy's feeds, the planted error included.

    Parameters
    ----------
    run : ToyRun
        The core chain, with Stages 1–5 run.
    base : dict, optional
        The run ids of the core chain's stages; default: the latest of each.

    Returns
    -------
    dict
        ``{"table", "ghost", "moved", "runs", "root"}``. ``table`` has the rows ``base``
        and ``nomine``: ``edges``, ``ghost`` (kt Content booked on Portua's
        ``Deposit → Mining`` over the years), ``planted_z``, ``planted_a_star`` (kt,
        gross mass), ``coverage`` and ``error`` (Σ|a* − truth| in kt Content), the last
        two over the edges both structures hold. ``ghost`` is that edge by year in each
        chain. ``moved`` is the change of ``a*`` (kt Content, variant less base) of the
        edges at Portua's smelter by year, the ghost's own first. ``runs`` are the
        variant's run ids and ``root`` its run tree.
    """
    base   = base or base_ids(run)
    nomine = toy.ToyRun(Path(run.root) / "nomine", NOMINE_CASE)
    feeds  = nomine.stage1(nomine=True)
    runs   = _run_stages(nomine, nomine.stage2(feeds), uncprop=True)
    shared = _by_edge(nomine, np.zeros(nomine.acc.n_edges)).index
    a      = {"base": _astar_by_edge(run, base["opt"]),
              "nomine": _astar_by_edge(nomine, runs["opt"])}
    labels = run.acc.edge_labels()
    ids    = [toy_world.edge_id(run.acc, *e, toy_world.YEARS[0], toy_world.CONTENT)
              for e in _SMELTER]
    moved  = pd.DataFrame({e: _edge_at(a["nomine"], e) - _edge_at(a["base"], e)
                           for e in _SMELTER}).T
    moved.index = labels.loc[ids].to_numpy()
    return {"table": pd.DataFrame([_repair_row(run, base, shared),
                                   _repair_row(nomine, runs, shared)],
                                  index=["base", "nomine"]),
            "ghost": pd.DataFrame({k: _edge_at(v, _GHOST_EDGE) for k, v in a.items()}),
            "moved": moved, "runs": {"feed": feeds, **runs}, "root": nomine.root}


# =============================================================================
# The bridge: three seams, each a few lines (#61, notebook 09)
# =============================================================================

class ScrapShareSeed(BaseImputer):
    """Seam 1, a ``BaseImputer``: seed an unwritten ``Scrap → Smelting`` leg (content) at
    ``share`` of the concentrate input its smelter already holds, σ = ``cv`` · seed. The
    ledger enforces no-overwrite and the scope declared here; nothing else is written."""

    def __init__(self, share: float = 0.10, cv: float = 0.5, id: str = "scrap_seed"):
        self.share, self.cv, self.id = share, cv, id

    def prepare(self, acc) -> None:
        em, content = acc.edge_meta, acc.valuation_roles.content
        self._scope = ((em["from_sector"] == "Scrap") & (em["to_sector"] == "Smelting")
                       & (em["valuation"] == content)).to_numpy()
        feed = em[(em["from_sector"] == "Concentrate") & (em["to_sector"] == "Smelting")
                  & (em["valuation"] == content)]
        self._inputs = {k: g["edge_id"].to_numpy()
                        for k, g in feed.groupby(["to_region", "time"])}

    def writer_scope(self, acc) -> np.ndarray:
        return self._scope

    def impute(self, ledger, step: int, acc) -> None:
        em = acc.edge_meta
        for e in np.flatnonzero(self._scope):
            src = self._inputs[(em["to_region"].iat[e], em["time"].iat[e])]
            src = src[np.isfinite(ledger.f[src])]
            if src.size and np.isnan(ledger.f[e]):
                v = self.share * float(ledger.f[src].sum())
                ledger.write(e, v, self.cv * v, step, "scrap_share_seed",
                             list(src), [self.share] * len(src))


class NetStockRow(BaseConstraintBuilder):
    """Seam 2, a ``BaseConstraintBuilder``: one soft row per region and year, the net
    stock change ``Metal → Stock`` (content) = 0 at ``sigma`` kt Content. The row's
    ``row_meta`` carries its identity; nothing parses its id."""

    def __init__(self, sigma: float = 0.1):
        self.sigma = sigma

    def build(self, acc) -> ConstraintBlock:
        em, content = acc.edge_meta, acc.valuation_roles.content
        hit = em[(em["to_sector"] == "Stock") & (em["valuation"] == content)]
        m, meta = len(hit), pd.DataFrame({c: [None] * len(hit) for c in ROW_META_COLS})
        meta["constraint_id"] = [build_constraint_id("sum", "netstock", r, year=t)
                                 for r, t in zip(hit["to_region"], hit["time"])]
        meta["type"], meta["variant"] = "sum", "netstock"
        meta["is_hard"], meta["sense"] = False, "eq"
        meta["time"], meta["valuation"] = hit["time"].to_numpy(), content
        meta["sector"], meta["region"] = "Stock", hit["to_region"].to_numpy()
        G = sp.csr_matrix((np.ones(m), (np.arange(m), hit["edge_id"].to_numpy())),
                          shape=(m, acc.n_edges))
        return ConstraintBlock(G, np.zeros(m), np.full(m, self.sigma), meta)


def write_ministry(run_root, seed: int = toy_world.SEED) -> Path:
    """Write the Ministry's table as the three files of a registered feed.

    The *Ministry* reports the smelters' refined output (content) in exactly the two
    region-years the Bureau did not publish, noisy at the Bureau's pedigree. The files go
    to ``<run_root>/input/feed/ministry/current/``, the layout of a feed a user registers:
    ``values.csv`` (the raw table, in the Ministry's vocabulary), ``conc.xlsx`` (one sheet
    for each concordance map) and ``meta.xlsx`` (the pedigree scores). The values are
    drawn from the toy's ground truth here, so that a notebook reads a table and never the
    truth.

    Parameters
    ----------
    run_root : str or path-like
        The data dir.
    seed : int, default ``toy_world.SEED``
        The seed of the truth and of the noise.

    Returns
    -------
    pathlib.Path
        The folder of the three files.
    """
    truth = toy_world.truth(seed).set_index(toy_world.EDGE_KEY)["value"]
    rows = [(t, r, "smelter", "refined", toy_world.BUREAU_UNIT,
             float(truth.loc[(t, toy_world.CONTENT, "Smelting", r, "Metal", r)]))
            for r, t in toy_world.BUREAU_GAPS]
    raw = pd.DataFrame(rows, columns=["Year", "Region", "Process", "Item", "Unit",
                                      "_truth"])
    meta = dataclasses.replace(toy_world.feed_metadata("bureau"), feed_name="ministry")
    eps = np.random.default_rng([seed, 4]).standard_normal(len(raw))
    raw = raw.assign(Value=raw.pop("_truth")
                     * (1 + meta.to_pedigree_scores().total_cv() * eps))
    maps = toy_world.concordance_maps(
        {"smelter": "Smelting", "refined": "Metal"}, {r: r for r in toy_world.REGIONS},
        {toy_world.BUREAU_UNIT: toy_world.CONTENT},
        [("Year", "src_time"), ("Unit", "src_valuation"), ("Region", "src_region_from"),
         ("Region", "src_region_to"), ("Process", "src_sector_from"),
         ("Item", "src_sector_to")])
    scores = {"Reliability": meta.reliability, "Completeness": meta.completeness,
              "Temporal_correlation": meta.temporal_correlation,
              "Geographical_correlation": meta.geographical_correlation,
              "Other_correlation": meta.other_correlation}
    sheet = pd.DataFrame({"Grouping": "Unc", "Meta_name": list(scores),
                          "Value": list(scores.values())})
    sheet.loc[len(sheet)] = ["Ident.", "Feed_name", "ministry"]
    folder = toy_world.run_tree(run_root)["input"] / "feed" / "ministry" / "current"
    folder.mkdir(parents=True, exist_ok=True)
    raw.to_csv(folder / "values.csv", index=False)
    with pd.ExcelWriter(folder / "conc.xlsx") as xl:
        for name, table in maps.items():
            table.to_excel(xl, sheet_name=name[:-3], index=False)
    sheet.to_excel(folder / "meta.xlsx", index=False)
    return folder


def fourth_feed(run: toy.ToyRun, seed: int = toy_world.SEED) -> str:
    """Seam 3: a fourth feed that Stage 1 reads from a table. :func:`write_ministry`
    writes the Ministry's three files; a ``FeedSpec`` names how to load them and
    ``run_feed`` registers the feed run. Returns its feed run id."""
    write_ministry(run.root, seed)
    spec = FeedSpec("ministry", load_raw=lambda p: pd.read_csv(p, dtype={"Year": str}),
                    load_tables=lambda p: pd.read_excel(p, sheet_name=None, dtype=str))
    return run_feed(spec, acc_id=run.case.acc_id, data_dir=str(run.root), diag=False).run_id


def run_seams(run: toy.ToyRun, base: Optional[dict] = None,
              label: str = "toy_seams") -> dict:
    """Stages 2–4 of the toy with the three seams in: the Ministry joins the feeds, the
    ``ScrapShareSeed`` joins the terminal imputers (before the ``TimeImputer``) and the
    ``NetStockRow`` joins the builders. Returns ``{"runs": {...}, "n_seeded": int}``,
    ``n_seeded`` the edges the seed wrote."""
    base  = base or base_ids(run)
    feeds = run.feed_run_ids(base["imp"])
    feeds["ministry"] = fourth_feed(run)
    spec = dataclasses.replace(
        toy.CASE.imp, terminal=lambda ctx: [ScrapShareSeed()] + toy.terminal(ctx))
    case = dataclasses.replace(
        toy.CASE, imp=spec, const=dataclasses.replace(
            toy.CASE.const, builders=lambda ctx: toy.builders(ctx) + [NetStockRow()]))
    exp  = run.variant(label, case)
    runs = _run_stages(exp, exp.stage2(feeds))
    log  = ImputationRunRegistry(str(run.tree["imp"])).load(
        runs["imp"]).imputation_log.as_dataframe()
    return {"runs": {"feed": feeds, **runs},
            "n_seeded": int((log["imputer_id"] == "scrap_seed").sum())}
