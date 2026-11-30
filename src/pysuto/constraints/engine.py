"""
engine.py
=========
``ConstraintEngine`` — orchestrator that runs a registered list of
:class:`BaseConstraintBuilder` instances, assembles the static G matrix
once, and produces per-timestep (c, σ_c) overlays. Each job it orchestrates has its
own module and its own tests:

* :mod:`pysuto._sigma_lift`        — the Lp lift of σ_a and σ_c.
* :mod:`pysuto.constraints.anchors` — the no-data σ_a anchor and the pin's edges.
* :mod:`pysuto.constraints.bounds`  — the prior box and the pin of the flow bounds.
* :mod:`pysuto.constraints.partition` — the per-year blocks of G.
* :mod:`pysuto.constraints.validate` — the raising validator and the logging report.

Includes the engine-local helper :func:`_concat_blocks` — vstack a list of
:class:`ConstraintBlock` into one.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from pysuto._sigma_lift import SigmaLift
from pysuto.logging import get_logger
from pysuto.lp import P_DEFAULT
from pysuto.registry import ConstraintRunRegistry, make_run_id

from .anchors import NodataAnchor, pin_mask, require_flat_prior
from .base import BaseConstraintBuilder, ConstraintBlock, _empty_block
from .bounds import apply_prior_box, pin_to_zero
from .naming import soft_row_mask
from .partition import partition_G_by_time
from .run  import ConstraintRun
from .validate import report, validate, validate_ratio_bounds

_log = get_logger(__name__)


def _concat_blocks(blocks: list[ConstraintBlock], n_edges: int) -> ConstraintBlock:
    non_empty = [b for b in blocks if b.G_rows.shape[0] > 0]
    if not non_empty:
        return _empty_block(n_edges)
    return ConstraintBlock(
        G_rows   = sp.vstack([b.G_rows for b in non_empty], format="csr"),
        c        = np.concatenate([b.c for b in non_empty]),
        sigma_c  = np.concatenate([b.sigma_c for b in non_empty]),
        row_meta = pd.concat([b.row_meta for b in non_empty], ignore_index=True),
    )


class ConstraintEngine:
    """
    Orchestrates an ordered list of BaseConstraintBuilder instances.

    Usage::

        engine = ConstraintEngine(acc_struct, sigma_a_cv_min=..., sigma_a_abs_floor=...,
                                  sigma_c_cv_min=..., sigma_c_abs_floor=...,
                                  nodata_anchor_cv=...)   # the case's σ knobs
        engine.register(MassBalanceBuilder())
        engine.register(SumConstraintBuilder.from_mask_anchor(acc_struct, mask, f_agg,
                        sigma_cv=..., p=...))
        engine.register(RatioConstraintBuilder.from_csv("params.csv", acc_struct,
                        sigma_rel_floor=..., scale_abs_floor=...))
        engine.register(RatioBoundBuilder.from_csv("params.csv", acc_struct))
        engine.register(FlowBoundsBuilder())

        run = engine.run(agg_result, timesteps=["2010", "2011", ...])

    run.G is built once from all static blocks.
    run.timestep_data[t] = {"c": ..., "sigma_c": ...} is assembled per timestep
    by overlaying dynamic blocks onto the static c / sigma_c.
    """

    def __init__(
        self,
        acc_struct,
        storage_dir: str = "data/proc/const",
        *,
        sigma_a_cv_min:    float,
        sigma_a_abs_floor: float,
        sigma_c_cv_min:    float,
        sigma_c_abs_floor: float,
        p: float = P_DEFAULT,
        prior_box_k: Optional[float] = None,
        nodata_anchor_cv: float,
        nodata_anchor_exclude_sectors: tuple = (),
        nodata_anchor_exempt_mask: Optional[np.ndarray] = None,
        pin_flat_prior_zeros: bool = False,
        pin_exclude_sectors: tuple = (),
    ):
        self.acc_struct  = acc_struct
        self._builders:  list[BaseConstraintBuilder] = []
        self._registry   = ConstraintRunRegistry(storage_dir)
        self._p                 = float(p)
        self._lift_a = SigmaLift(float(sigma_a_cv_min), float(sigma_a_abs_floor), self._p)
        self._lift_c = SigmaLift(float(sigma_c_cv_min), float(sigma_c_abs_floor), self._p)
        self._prior_box_k       = float(prior_box_k) if prior_box_k else None
        # The exemption is per edge (ADR 0013 amendment 3); None keeps the sector rule
        # of nodata_anchor_exclude_sectors.
        self._nodata_anchor = NodataAnchor(
            cv              = float(nodata_anchor_cv),
            abs_floor       = float(sigma_a_abs_floor),
            exclude_sectors = tuple(nodata_anchor_exclude_sectors),
            exempt_mask     = (None if nodata_anchor_exempt_mask is None
                               else np.asarray(nodata_anchor_exempt_mask, dtype=bool)))
        self._pin_flat_prior_zeros = bool(pin_flat_prior_zeros)
        self._pin_exclude_sectors  = tuple(pin_exclude_sectors)

    def register(self, builder: BaseConstraintBuilder) -> None:
        self._builders.append(builder)

    def _overlay_timesteps(self, static_blocks, c_static, sc_static, f_agg, sigma_agg,
                           timesteps) -> dict:
        """``{t: {"c", "sigma_c"}}``: the static c / σ_c with each builder's dynamic block
        laid over its own static rows (matched by position)."""
        acc = self.acc_struct
        timestep_data: dict[str, dict] = {}
        for t in timesteps:
            t_label = str(t)
            c_t       = c_static.copy()
            sigma_c_t = sc_static.copy()

            # Track which static rows each dynamic block covers
            row_offset = 0
            for b, sb in zip(self._builders, static_blocks):
                dyn = b.build_dynamic(acc, f_agg, sigma_agg, t_label)
                bM  = sb.G_rows.shape[0]
                # an empty dynamic block means "nothing varies": the static c / σ_c stay
                if dyn.G_rows.shape[0] > 0 and dyn.G_rows.shape[0] != bM:
                    raise ValueError(
                        f"{type(b).__name__}.build_dynamic returned "
                        f"{dyn.G_rows.shape[0]} rows at t={t_label}, its static block "
                        f"has {bM}: the dynamic overlay is matched to the static rows "
                        f"by position")
                if dyn.G_rows.shape[0] == bM and bM > 0:
                    c_t[row_offset: row_offset + bM]       = dyn.c
                    sigma_c_t[row_offset: row_offset + bM] = dyn.sigma_c
                row_offset += bM

            timestep_data[t_label] = {"c": c_t, "sigma_c": sigma_c_t}
        return timestep_data

    def run(
        self,
        agg_result,
        timesteps:    list,
        agg_id:       str = "",
        run_id:       Optional[str] = None,
        label:        str = "",
        persist:      bool = True,
        diag_plot:    bool = False,
        parents:      Optional[dict] = None,
        stage_config: Optional[dict] = None,
        diag_year:    Optional[str] = None,
    ) -> ConstraintRun:
        """
        Build G once, then assemble c(t) / sigma_c(t) for each timestep.

        Parameters
        ----------
        agg_result  : AggregationResult with f_agg and sigma_agg
        timesteps   : ordered list of time labels (strings or ints)
        agg_id      : provenance identifier for the agg_result. If empty and
                      ``agg_result._imp_run_id`` is set (i.e. the result came
                      out of ImputationRunRegistry.register/load), that run_id
                      is used automatically.
        run_id      : explicit run ID; auto-generated if None
        persist     : if True, save to registry
        diag_plot   : if True, generate and save ConstDiagnostic figures to
                      {storage_dir}/{run_id}/diag/ after the run
        diag_year   : the year ``diag_plot`` focuses on (default ``timesteps[0]``)
        """
        if not agg_id:
            agg_id = getattr(agg_result, "_imp_run_id", None) or ""
        acc        = self.acc_struct
        n_edges    = acc.n_edges
        f_agg      = agg_result.f_agg
        sigma_agg  = agg_result.sigma_agg

        # ── 0. NaN precondition ───────────────────────────────────────
        # The downstream solver (Stage 3b) requires a fully-defined prior.
        # Register pysuto.impute.FlatPriorImputer last in the imputation
        # pipeline (or halt upstream) to satisfy this contract.
        if np.isnan(f_agg).any() or np.isnan(sigma_agg).any():
            n_nan_f = int(np.isnan(f_agg).sum())
            n_nan_s = int(np.isnan(sigma_agg).sum())
            raise ValueError(
                f"agg_result contains NaN (f_agg: {n_nan_f}, sigma_agg: {n_nan_s}). "
                f"Register FlatPriorImputer last in the imputation pipeline "
                f"(or halt upstream) to ensure a fully-defined prior before "
                f"constraint building."
            )

        # ── 0a. Flat-prior-zero pin mask (from the Stage-2 flag) ───────
        # The flag is per edge and independent of σ, which Lp regularization
        # and the no-data σ anchor overwrite on exactly these edges. When
        # enabled, these genuine no-data leaves are pinned to [0, 0] in the flow
        # bounds below — "no feed data ⇒ no flow". The exclusion set spares
        # structurally-determined edges (extraction chain + SEM residual
        # outputs); see ADR 0013.
        flat_prior = (require_flat_prior(agg_result)
                      if self._nodata_anchor.cv > 0 or self._pin_flat_prior_zeros
                      else None)
        pin = (pin_mask(flat_prior, acc, self._pin_exclude_sectors)
               if self._pin_flat_prior_zeros else None)

        # ── 0b. σ_a prior Lp regularization ───────────────────────────
        # Lifts unphysically tight σ on edges via the same Lp recipe used
        # in impute.py. Operates on sigma_agg BEFORE build_dynamic, so the
        # regularized σ also flows into p_mean-mode σ_c propagation.
        #
        # This ordering is deliberate (see REP 2026-05-13 §7 and the
        # FlatPriorImputer docstring): the relative CV term
        # `sigma_a_cv_min · |a₀|` is a *modeling* claim about how tightly
        # we believe σ_a, not a numerical safeguard, so it should flow
        # into σ_c. The absolute floor `sigma_a_abs_floor` is the safety
        # net — once the FlatPrior 3-level scale cascade is in place it
        # should essentially never fire on imputer-filled edges.
        sigma_agg = self._lift_a.lift_prior(sigma_agg, f_agg)

        # ── 0c. No-data ("flat-prior") σ_a magnitude anchor ───────────
        # Replaces the global-median σ fallback (≈1e6) on no-data edges
        # (a₀=0) outside the extraction front-end with a sector-appropriate
        # scale, so the zero prior actually pulls and these edges stop
        # absorbing mass routed through data-free subgraphs. Runs after Lp
        # regularization so the anchored σ_a flows into a0.npy/sigma_a.npy
        # and p_mean-mode σ_c propagation.
        sigma_agg = self._nodata_anchor.apply(f_agg, sigma_agg, acc, flat_prior)

        # ── 1. Build static G (time-invariant) ────────────────────────
        static_blocks = [b.build_static(acc) for b in self._builders]
        static_full   = _concat_blocks(static_blocks, n_edges)
        G_static      = static_full.G_rows
        c_static      = static_full.c.copy()
        sc_static     = static_full.sigma_c.copy()
        row_meta      = static_full.row_meta.copy()
        M             = G_static.shape[0]

        validate_ratio_bounds(G_static, row_meta)

        _log.info("ConstraintEngine: G shape (%d, %d)", M, n_edges)

        # ── 2. Per-timestep c and sigma_c ─────────────────────────────
        timestep_data = self._overlay_timesteps(
            static_blocks, c_static, sc_static, f_agg, sigma_agg, timesteps)

        # ── 2b. σ_c prior Lp regularization (soft rows only) ───────────
        # Lifts unphysically tight σ on soft constraint rows via the same
        # Lp recipe used for σ_a. Hard rows keep σ_c = 0 — the solver
        # never reads them.
        self._lift_c.lift_rows(timestep_data, soft_row_mask(row_meta))

        # ── 2c. Per-t partition of G ──────────────────────────────────
        # No constraint builder couples edges across t, so the monolithic G
        # is exactly block-diagonal by time. Slice rows by row_meta["time"]
        # and columns by acc.edge_index["time"]; this lossless partition is
        # what the solver and uncprop consume to skip ~96.7% of dead cols
        # at each per-t solve.
        G_blocks, edge_cols_by_t = partition_G_by_time(
            G_static, row_meta, acc.edge_index, timesteps,
        )
        if G_blocks:
            first_t = next(iter(G_blocks))
            G0 = G_blocks[first_t]
            _log.info(
                "Per-t partition: %d timesteps × (%d rows × %d cols) blocks "
                "→ per-t solve is %.1f× smaller than the global %d × %d QP",
                len(G_blocks), G0.shape[0], G0.shape[1],
                (M * n_edges) / max(G0.shape[0] * G0.shape[1], 1),
                M, n_edges,
            )

        # ── 2d. Per-t cold prior  a_prior(t) = f_agg sliced to year-t edges ──
        # The optimiser's prior is time-variant: a_prior(t0) = f_agg (cold seed)
        # and a_prior(t>0) = a_post(t-1) under warm-start. Here we store only the
        # cold per-period seed (f_agg restricted to the year's edges, in cols_t
        # order); the warm chain is produced by the solver at solve time. Block
        # path only — the legacy full-vector path keeps using the global prior.
        for t_label, td in timestep_data.items():
            cols_t = edge_cols_by_t.get(t_label)
            if cols_t is not None:
                td["a_prior"] = f_agg[np.asarray(cols_t)].copy()

        # ── 3. Assemble ConstraintRun ──────────────────────────────────
        if run_id is None:
            run_id = make_run_id("const")

        l_box, u_box = apply_prior_box(
            acc.bounds.l.copy(), acc.bounds.u.copy(), f_agg, sigma_agg,
            self._prior_box_k,
        )
        if pin is not None:
            l_box, u_box = pin_to_zero(l_box, u_box, pin)

        cr = ConstraintRun(
            G              = G_static,
            row_meta       = row_meta,
            a0             = f_agg.copy(),
            sigma_a        = sigma_agg.copy(),
            u              = u_box,
            l              = l_box,
            timestep_data  = timestep_data,
            run_id         = run_id,
            acc_id         = acc.id,
            agg_id         = agg_id,
            created_at     = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            label          = label,
            _p             = self._p,
            G_blocks       = G_blocks,
            edge_cols_by_t = edge_cols_by_t,
        )

        report(cr, acc)
        validate(cr, acc)

        if persist:
            self._registry.register(cr, parents=parents, stage_config=stage_config)

        if diag_plot:
            # function-local: diag.const imports constraints.naming, so a module-level
            # import here would close a cycle (diag is a leaf, architecture.md)
            from ..diag import ConstDiagnostic, ConstStatsDiagnostic
            odir = os.path.join(self._registry.storage_dir, cr.run_id, "diag")
            year = str(diag_year if diag_year is not None else timesteps[0])
            ConstDiagnostic(cr, label=cr.run_id, year=year).plot(odir=odir)
            ConstStatsDiagnostic(cr, years=(year,)).write(odir)

        return cr
