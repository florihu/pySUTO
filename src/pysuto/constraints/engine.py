"""
engine.py
=========
``ConstraintEngine`` — orchestrator that runs a registered list of
:class:`BaseConstraintBuilder` instances, stacks their blocks into one G matrix
once, and reads each year's (c, σ_c) from it. Each job it orchestrates has its
own module and its own tests:

* :mod:`pysuto._sigma_lift`        — the Lp lift of σ_a and σ_c.
* :mod:`pysuto.constraints.activation` — the rows of one year: which are active, their c, σ_c.
* :mod:`pysuto.constraints.anchors` — the no-data σ_a anchor and the pin's edges.
* :mod:`pysuto.constraints.bounds`  — the prior box and the pin of the flow bounds.
* :mod:`pysuto.constraints.partition` — the per-year blocks of G.
* :mod:`pysuto.constraints.validate` — the raising validator and the logging report.

"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from pysuto._sigma_lift import SigmaLift
from pysuto.logging import get_logger
from pysuto.registry import ConstraintRunRegistry, make_run_id

from .anchors import NodataAnchor, pin_mask, require_flat_prior
from .activation import rows_at
from .base import BaseConstraintBuilder, concat_blocks
from .bounds import apply_prior_box, pin_to_zero
from .naming import soft_row_mask
from .partition import partition_G_by_time
from .run  import ConstraintRun
from .validate import report, validate, validate_ratio_bounds

_log = get_logger(__name__)


@dataclass(frozen=True)
class EngineKnobs:
    """The knobs of Stage 3 that the engine reads, filled by the case's section
    (:meth:`pysuto.case.ConstSection.engine_knobs`). Every field is required: the case
    owns each value, and neither the engine nor a builder has a default of its own.

    ``p`` is the Lp exponent; ``sigma_a_*`` and ``sigma_c_*`` are the relative and the
    absolute σ floors of the Lp lift (:class:`pysuto._sigma_lift.SigmaLift`);
    ``prior_box_k`` is the half-width in σ_a of the prior box (``None``: off);
    ``nodata_anchor_*`` are the no-data σ anchor's cv and spared sectors (ADR 0013);
    ``pin_*`` switch on the flat-prior pin and name the sectors it spares.
    """
    p:                             float
    sigma_a_cv_min:                float
    sigma_a_abs_floor:             float
    sigma_c_cv_min:                float
    sigma_c_abs_floor:             float
    prior_box_k:                   Optional[float]
    nodata_anchor_cv:              float
    nodata_anchor_exclude_sectors: tuple
    pin_flat_prior_zeros:          bool
    pin_exclude_sectors:           tuple


class ConstraintEngine:
    """Orchestrate an ordered list of ``BaseConstraintBuilder`` instances.

    Usage::

        engine = ConstraintEngine(acc_struct, knobs=section.engine_knobs())
        engine.register(MassBalanceBuilder())
        engine.register(SumConstraintBuilder.from_mask_anchor(acc_struct, mask, f_agg,
                        sigma_cv=..., p=...))
        engine.register(RatioConstraintBuilder.from_csv("params.csv", acc_struct,
                        sigma_rel_floor=..., scale_abs_floor=...))
        engine.register(RatioBoundBuilder.from_csv("params.csv", acc_struct))
        engine.register(FlowBoundsBuilder())

        run = engine.run(agg_result, timesteps=["2010", "2011", ...])

    run.G is built once from the builders' blocks.
    run.timestep_data[t] = {"c": ..., "sigma_c": ...} is read per timestep from the
    stacked block (:func:`pysuto.constraints.activation.rows_at`).

    Parameters
    ----------
    acc_struct : AccountingStructure
        The structure the builders build on.
    storage_dir : str, default "data/proc/const"
        The directory of the constraint run registry.
    knobs : object
        The case's ``EngineKnobs``.
    nodata_anchor_exempt_mask : numpy.ndarray or None, default None
        The per-edge exemption from the no-data anchor; data and no knob.
    """

    def __init__(
        self,
        acc_struct,
        storage_dir: str = "data/proc/const",
        *,
        knobs: EngineKnobs,
        nodata_anchor_exempt_mask: Optional[np.ndarray] = None,
    ):
        self.acc_struct  = acc_struct
        self._builders:  list[BaseConstraintBuilder] = []
        self._registry   = ConstraintRunRegistry(storage_dir)
        self._p                 = float(knobs.p)
        self._lift_a = SigmaLift(float(knobs.sigma_a_cv_min),
                                 float(knobs.sigma_a_abs_floor), self._p)
        self._lift_c = SigmaLift(float(knobs.sigma_c_cv_min),
                                 float(knobs.sigma_c_abs_floor), self._p)
        self._prior_box_k       = float(knobs.prior_box_k) if knobs.prior_box_k else None
        # The exemption is per edge (ADR 0013 amendment 3); None keeps the sector rule
        # of nodata_anchor_exclude_sectors.
        self._nodata_anchor = NodataAnchor(
            cv              = float(knobs.nodata_anchor_cv),
            abs_floor       = float(knobs.sigma_a_abs_floor),
            exclude_sectors = tuple(knobs.nodata_anchor_exclude_sectors),
            exempt_mask     = (None if nodata_anchor_exempt_mask is None
                               else np.asarray(nodata_anchor_exempt_mask, dtype=bool)))
        self._pin_flat_prior_zeros = bool(knobs.pin_flat_prior_zeros)
        self._pin_exclude_sectors  = tuple(knobs.pin_exclude_sectors)

    def register(self, builder: BaseConstraintBuilder) -> None:
        """Append a builder; builders run in registration order.

        Parameters
        ----------
        builder : BaseConstraintBuilder
            The builder to register.
        """
        self._builders.append(builder)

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
        """Build G once, then assemble c(t) / sigma_c(t) for each timestep.

        Parameters
        ----------
        agg_result : AggregationResult
            The aggregation with ``f_agg`` and ``sigma_agg``; neither may hold a NaN.
        timesteps : list
            Ordered time labels (strings or ints).
        agg_id : str, default ""
            Provenance identifier for ``agg_result``. If empty and
            ``agg_result._imp_run_id`` is set (the result came out of
            ``ImputationRunRegistry.register`` or ``load``), that run id is used.
        run_id : str or None, default None
            Explicit run id; generated if ``None``.
        label : str, default ""
            A free label stored on the run.
        persist : bool, default True
            Save the run to the registry.
        diag_plot : bool, default False
            Generate and save the ``ConstDiagnostic`` figures to
            ``{storage_dir}/{run_id}/diag/`` after the run.
        parents : dict or None, default None
            The upstream provenance recorded in the sidecar.
        stage_config : dict or None, default None
            The stage configuration recorded in the sidecar.
        diag_year : str or None, default None
            The year ``diag_plot`` focuses on; ``timesteps[0]`` when ``None``.

        Returns
        -------
        ConstraintRun
            The matrix ``G``, its per-year blocks and the per-year ``c`` and ``σ_c``.

        Raises
        ------
        ValueError
            If ``agg_result`` holds a NaN in ``f_agg`` or ``sigma_agg``.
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
        # in impute.py. Operates on sigma_agg BEFORE rows_at reads it, so the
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

        # ── 1. Build G (time-invariant) ───────────────────────────────
        block    = concat_blocks([b.build(acc) for b in self._builders], n_edges)
        G_static = block.G_rows
        row_meta = block.row_meta.copy()
        M        = G_static.shape[0]

        validate_ratio_bounds(G_static, row_meta)

        _log.info("ConstraintEngine: G shape (%d, %d)", M, n_edges)

        # ── 2. Per-timestep c and sigma_c ─────────────────────────────
        timestep_data = {}
        for t in timesteps:
            c_t, sigma_c_t = rows_at(block, str(t), f_agg, sigma_agg)
            timestep_data[str(t)] = {"c": c_t, "sigma_c": sigma_c_t}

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
        # order); the warm chain is produced by the solver at solve time.
        for t_label, td in timestep_data.items():
            td["a_prior"] = f_agg[np.asarray(edge_cols_by_t[t_label])].copy()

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
