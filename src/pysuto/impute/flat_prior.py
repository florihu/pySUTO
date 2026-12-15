"""
flat_prior.py
=============
``FlatPriorImputer`` — final-fallback flat prior (f=0, large σ) for residual NaN.

Module-local :func:`_build_group_ids` (single class user — :class:`FlatPriorImputer`)
lives here too.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from pysuto.logging import get_logger
from pysuto.lp import P_DEFAULT
from pysuto.relation.param_relation import expand_edge_index

from .base import BaseImputer

logger = get_logger(__name__)


def _build_group_ids(keys: list[tuple]) -> tuple[np.ndarray, int]:
    """
    Hash a list of per-edge tuple keys to dense integer group ids.

    Returns ``(group_id, n_groups)`` where ``group_id[i]`` is the
    zero-based id of edge i's group. Order of first occurrence determines
    id assignment, which keeps results deterministic.
    """
    group_id = np.empty(len(keys), dtype=np.int64)
    seen: dict = {}
    for i, k in enumerate(keys):
        g = seen.get(k)
        if g is None:
            g = len(seen)
            seen[k] = g
        group_id[i] = g
    return group_id, len(seen)


class FlatPriorImputer(BaseImputer):
    """Fill every residual-NaN edge with a flat prior, the final fallback.

    Two modes:

    ``mode='magnitude_aware'`` (default)
        Fills any residual-NaN edges with a flat prior sized by an
        accounting-mask CV × group scale::

            f_j     = 0
            σ_j     = CV(j) · scale(j)

        The CV is interpolated by the coverage of the neighbourhood and the scale
        comes from a 3-level cascade of edge groups; level 3 is the median of the
        edge's own valuation (1.0 for a valuation without a finite non-zero value).

    ``mode='noisy_zero'`` (test mode for the scale-collapse hypothesis)
        Fills every residual-NaN edge with ``f_j = 0, σ_j = sigma_high``
        (a single user-supplied constant). The intent is to drive the
        prior weight ``1/σ_j²`` so close to zero that FlatPrior-filled
        edges contribute essentially nothing to the QP objective; the
        optimizer then determines them from constraints alone. Bypasses
        all cv_by_mask / cascade machinery.

    Register LAST in the cascade; ``ConstraintEngine.run()`` will refuse a
    NaN-bearing agg_result without it.

    Parameters
    ----------
    acc_struct : AccountingStructure
        Provides ``acc_struct.masks`` (named bool arrays) and the edge /
        node index DataFrames for group-key construction. Required in
        both modes (the engine asserts ``n_edges`` matches at fill time).
    cv_by_mask : dict of str to tuple of float, or None, default None
        ``magnitude_aware`` only — required there. Mapping
        ``mask_name → (cv_lo, cv_hi)``. Insertion order encodes priority
        (first-matching mask wins). A scalar ``cv`` is accepted and treated as
        ``(cv, cv)`` (no density modulation). Each name must be resolvable either in
        ``masks`` (caller-supplied overlay) or ``acc_struct.masks``. Every
        ``cv_hi`` must be ``<= 1.0``. Ignored in ``noisy_zero`` mode.
    default_cv : float or None, default None
        ``magnitude_aware`` only — required there. CV applied to edges
        that match no listed mask. Used as a single value, no density
        modulation. Must be ``<= 1.0``. Ignored in ``noisy_zero`` mode.
    p : float, default ``P_DEFAULT``
        Lp exponent for downstream uncertainty propagation (recorded in ``config()``;
        not used inside this imputer directly).
    masks : dict of str to numpy.ndarray, or None, default None
        ``magnitude_aware`` only. Optional overlay of caller-supplied
        boolean masks (shape ``(n_edges,)``). Looked up before
        ``acc_struct.masks`` when resolving names in ``cv_by_mask``.
        Use to inject masks not registered on the accounting structure
        (e.g. row-specific sub-masks computed in the init script).
        Ignored in ``noisy_zero`` mode.
    mode : str, default "magnitude_aware"
        ``"magnitude_aware"`` (``σ = CV(j) · scale(j)``) or ``"noisy_zero"``
        (test mode: ``σ = sigma_high`` constant).
    sigma_high : float or None, default None
        ``noisy_zero`` only — required there. The single σ value
        written for every filled edge. Must be strictly positive.
    id : str or None, default None
        The provenance id; the class name when ``None``.

    Raises
    ------
    ValueError
        If ``mode`` is unknown, a required argument of the mode is missing, a CV
        exceeds 1.0 or ``acc_struct.n_edges`` disagrees with its edge index.
    KeyError
        If a mask name of ``cv_by_mask`` resolves in neither ``masks`` nor
        ``acc_struct.masks``.
    """

    def __init__(
        self,
        acc_struct,
        cv_by_mask: Optional[dict[str, tuple[float, float]]] = None,
        default_cv: Optional[float] = None,
        p: float = P_DEFAULT,
        masks: Optional[dict[str, np.ndarray]] = None,
        mode: str = "magnitude_aware",
        sigma_high: Optional[float] = None,
        id: Optional[str] = None,
    ) -> None:
        self.id = id or type(self).__name__
        self.mode = str(mode)
        if self.mode not in ("magnitude_aware", "noisy_zero"):
            raise ValueError(
                f"FlatPriorImputer: unknown mode {self.mode!r}; "
                "expected 'magnitude_aware' or 'noisy_zero'"
            )

        self.p = float(p)
        self._source_path: Optional[str] = None
        # agg_result.coverage attached by ImputationEngine.run via
        # attach() before impute() is called.
        self._coverage: Optional[np.ndarray] = None
        self._n_edges = int(acc_struct.n_edges)

        if self.mode == "noisy_zero":
            if sigma_high is None or float(sigma_high) <= 0.0:
                raise ValueError(
                    "FlatPriorImputer(mode='noisy_zero') requires "
                    "sigma_high > 0"
                )
            self.sigma_high = float(sigma_high)
            # Magnitude-aware machinery left unbuilt — these attrs stay
            # absent so accidental reads in this mode raise loudly.
            return

        # ── magnitude_aware below ────────────────────────────────────────
        if cv_by_mask is None or default_cv is None:
            raise ValueError(
                "FlatPriorImputer(mode='magnitude_aware') requires both "
                "cv_by_mask and default_cv"
            )

        # Normalise scalar CV → (lo, hi) so back-compat callers still work.
        self.cv_by_mask: dict[str, tuple[float, float]] = {}
        for name, val in cv_by_mask.items():
            if isinstance(val, (tuple, list)):
                lo, hi = float(val[0]), float(val[1])
            else:
                lo = hi = float(val)
            self.cv_by_mask[name] = (lo, hi)

        for name, (_lo, hi) in self.cv_by_mask.items():
            if hi > 1.0:
                raise ValueError(
                    f"FlatPriorImputer: cv_hi for mask {name!r} is {hi} > 1.0"
                )

        self.default_cv = float(default_cv)
        if self.default_cv > 1.0:
            raise ValueError(
                f"FlatPriorImputer: default_cv is {self.default_cv} > 1.0"
            )

        acc_masks: dict = getattr(acc_struct, "masks", None) or {}
        overlay: dict = masks or {}

        # Pre-resolve mask name → bool ndarray (length n_edges) once.
        # Overlay takes precedence over acc_struct.masks.
        self._masks: list[tuple[str, np.ndarray]] = []
        for name in self.cv_by_mask:  # insertion order
            mask = overlay.get(name)
            if mask is None:
                mask = acc_masks.get(name)
            if mask is None:
                raise KeyError(
                    f"No mask {name!r} in overlay or acc_struct.masks. "
                    f"Available (overlay): {sorted(overlay)}; "
                    f"available (acc): {sorted(acc_masks)}"
                )
            self._masks.append((name, np.asarray(mask, dtype=bool)))

        # Pre-compute three integer group-id arrays per edge:
        #   level 1: (sector_from, entity_from, region_from, valuation) — narrow scale group
        #   level 2: (sector_from, valuation)                           — broader scale fallback
        #   density: (sector_from, region_from)                         — coverage-density neighbourhood
        ei_exp = expand_edge_index(acc_struct.edge_index, acc_struct.node_index)
        if len(ei_exp) != self._n_edges:
            raise ValueError(
                f"acc_struct.n_edges={self._n_edges} mismatches edge_index length={len(ei_exp)}"
            )

        sec_from = ei_exp["sector_from"].astype(str).to_numpy()
        ent_from = ei_exp["entity_from"].astype(str).to_numpy()
        reg_from = ei_exp["region_from"].astype(str).to_numpy()
        val_arr  = ei_exp["valuation"].astype(str).to_numpy()

        self._group_id,         self._n_groups        = _build_group_ids(
            list(zip(sec_from, ent_from, reg_from, val_arr))
        )
        self._group_id_level2,  self._n_groups_level2 = _build_group_ids(
            list(zip(sec_from, val_arr))
        )
        self._density_group_id, self._n_density_groups = _build_group_ids(
            list(zip(sec_from, reg_from))
        )
        self._val_id, self._n_valuations = _build_group_ids(list(val_arr))

    def attach(self, agg_result) -> None:
        """Receive the current aggregation result for density-aware CV.

        The imputer reads the per-edge ``coverage``. ``ImputationEngine.run`` calls
        this before each step.

        Parameters
        ----------
        agg_result : AggregationResult
            The Stage-2 aggregation; it must carry a ``coverage`` of shape
            ``(n_edges,)``.

        Raises
        ------
        ValueError
            If ``agg_result`` carries no coverage, or one of the wrong shape.
        """
        cov = getattr(agg_result, "coverage", None)
        if cov is None:
            raise ValueError("FlatPriorImputer.attach: agg_result carries no coverage")
        cov = np.asarray(cov, dtype=bool)
        if cov.shape != (self._n_edges,):
            raise ValueError(
                f"agg_result.coverage shape {cov.shape} != (n_edges={self._n_edges},)"
            )
        self._coverage = cov

    @property
    def source_paths(self) -> list[str]:
        """List the params files the imputer reads.

        Returns
        -------
        list of str
            Empty unless a source path is set.
        """
        return [self._source_path] if self._source_path else []

    def config(self) -> dict:
        """Return a JSON-serialisable snapshot of the imputer's configuration.

        Returns
        -------
        dict
            The mode and its parameters.
        """
        if self.mode == "noisy_zero":
            return {
                "mode":        "noisy_zero",
                "sigma_high":  self.sigma_high,
                "p":           self.p,
                "source_path": self._source_path,
            }
        return {
            "mode":        "magnitude_aware",
            "cv_by_mask":  {k: list(v) for k, v in self.cv_by_mask.items()},
            "default_cv":  self.default_cv,
            "p":           self.p,
            "source_path": self._source_path,
        }

    def _coverage_density(self) -> np.ndarray:
        """
        Per-edge fraction of `coverage == True` over the edge's
        (sector_from, region_from) neighbourhood.

        Raises
        ------
        RuntimeError  if no coverage has been attached (``ImputationEngine`` calls
                      ``attach()`` before ``impute()``)
        """
        if self._coverage is None:
            raise RuntimeError(
                "FlatPriorImputer: no coverage attached; "
                "ImputationEngine must call attach() before impute()."
            )

        cov = self._coverage.astype(float)
        sums   = np.bincount(self._density_group_id, weights=cov,
                             minlength=self._n_density_groups)
        counts = np.bincount(self._density_group_id,
                             minlength=self._n_density_groups).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            density_per_group = np.where(counts > 0, sums / counts, 1.0)
        return density_per_group[self._density_group_id]

    def _resolve_cv(self) -> np.ndarray:
        """
        Per-edge CV vector with two layers:

        1.  First-match-wins assignment of the edge's mask, using
            ``(cv_lo, cv_hi)`` for that mask.
        2.  Density-aware interpolation within the masked range::

                CV(j) = cv_lo + (cv_hi − cv_lo) · (1 − ρ(j))

            where ρ(j) is computed by ``_coverage_density``.

        Edges that match no listed mask receive ``self.default_cv``
        unchanged (single value, no density modulation).
        """
        cv       = np.full(self._n_edges, self.default_cv, dtype=float)
        assigned = np.zeros(self._n_edges, dtype=bool)
        density  = self._coverage_density()  # ρ(j) in [0, 1]

        for name, mask in self._masks:
            cv_lo, cv_hi = self.cv_by_mask[name]
            new = mask & ~assigned
            if not new.any():
                continue
            cv[new] = cv_lo + (cv_hi - cv_lo) * (1.0 - density[new])
            assigned |= new

        return cv

    def _resolve_scale(self, f: np.ndarray) -> np.ndarray:
        """
        Per-edge scale via 3-level cascade — see class docstring for the
        full rule. Only finite, non-zero ``|f|`` values contribute to any
        level; upstream-imputed zeros never pull the scale down to zero.
        """
        finite_nonzero = np.isfinite(f) & (f != 0.0)
        abs_f          = np.where(finite_nonzero, np.abs(f), 0.0)
        weight         = finite_nonzero.astype(float)

        # Level 1 — narrow group
        sums1   = np.bincount(self._group_id, weights=abs_f, minlength=self._n_groups)
        counts1 = np.bincount(self._group_id, weights=weight, minlength=self._n_groups)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean1 = np.where(counts1 > 0, sums1 / counts1, 0.0)

        # Level 2 — broader (sector_from, valuation) group
        sums2   = np.bincount(self._group_id_level2, weights=abs_f, minlength=self._n_groups_level2)
        counts2 = np.bincount(self._group_id_level2, weights=weight, minlength=self._n_groups_level2)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean2 = np.where(counts2 > 0, sums2 / counts2, 0.0)

        # Level 3 — median of finite, non-zero |f| of the edge's own valuation
        scale_l3 = np.ones(self._n_edges)      # a valuation with no value: unit scale
        for v in range(self._n_valuations):    # a loop over valuations, not edges
            own = self._val_id == v
            seen = own & finite_nonzero
            if seen.any():
                scale_l3[own] = float(np.median(abs_f[seen]))

        scale_l1 = mean1[self._group_id]
        scale_l2 = mean2[self._group_id_level2]

        scale = np.where(scale_l1 > 0, scale_l1,
                         np.where(scale_l2 > 0, scale_l2, scale_l3))
        return scale

    def writer_scope(self, acc) -> np.ndarray:
        """Declare every edge: the final fallback may fill whatever is still missing.

        Parameters
        ----------
        acc : AccountingStructure
            The structure the imputer runs on.

        Returns
        -------
        numpy.ndarray
            Bool, shape ``(n_edges,)``, all True.
        """
        return np.ones(acc.n_edges, dtype=bool)

    def impute(self, ledger, step: int, acc_struct) -> None:
        """Fill every still-missing edge with the flat prior of the mode.

        Parameters
        ----------
        ledger : PriorLedger
            The one write path of the prior.
        step : int
            The step number, logged on each entry.
        acc_struct : AccountingStructure
            The structure the imputer runs on.
        """
        f = ledger.f
        idx = np.where(np.isnan(f))[0]
        if idx.size == 0:
            return

        if self.mode == "noisy_zero":
            desc = "no data, no imputer matched: noisy-zero (f=0, σ=sigma_high)"
            ledger.write_many(idx, np.zeros(idx.size), np.full(idx.size, self.sigma_high),
                              step, "flat_prior_noisy_zero", desc)
            return

        cv_per_edge    = self._resolve_cv()
        scale_per_edge = self._resolve_scale(f)
        sigma_target   = cv_per_edge * scale_per_edge

        desc = "no data, no imputer matched: flat prior (cv·scale)"
        ledger.write_many(idx, np.zeros(idx.size), sigma_target[idx], step,
                          "flat_prior", desc)


