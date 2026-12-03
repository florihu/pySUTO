"""
time.py
=======
``TimeImputer`` — temporal interpolation / extrapolation per edge series.

The series of an edge — one ``(from_id, to_id, valuation)`` flow over the periods —
come from :mod:`pysuto.relation.edge_catalog`.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from pysuto.logging import get_logger
from pysuto.lp import P_DEFAULT, lp_combine
from pysuto.relation.edge_catalog import edge_catalog

from .base import BaseImputer

logger = get_logger(__name__)


class TimeImputer(BaseImputer):
    """Fill missing edges by temporal interpolation or extrapolation.

    Edges are grouped by (from_id, to_id, valuation).  Within each group,
    the sorted time series is scanned for gaps and filled according to method.
    "linear" with an observation on one side only carries the nearest observation
    (LOCF / NOCB) and logs it as ``time_linear``; ``interpolate_only`` forbids that
    carry, so a leading or trailing gap stays unfilled.

    Parameters
    ----------
    window : int, default 5
        Number of adjacent time steps to search (both directions for "linear" and
        "mean"; only backward for "locf"; only forward for "nocb"). Override
        per direction with ``window_before`` / ``window_after``.
    method : {"linear", "locf", "nocb", "mean"}, default "linear"
        "linear" is two-point linear interpolation, "locf" carries the last
        observation forward, "nocb" carries the next observation backward and "mean"
        is the unweighted mean within the window.
    min_obs : int, default 1
        Minimum non-NaN observations required within the window; read by "mean" only
        (the other methods need one or two observations by construction).
    gap_inflation : float, default 1.0
        σ multiplier per time-step gap (1.0 = none); applied by "linear", "locf" and
        "nocb", not by "mean" (its σ is the Lp combination of the window's σ).
    window_before : int or None, default None
        Override of the backward window; ``window`` when ``None``.
    window_after : int or None, default None
        Override of the forward window; ``window`` when ``None``.
    interpolate_only : bool, default False
        Forbid the one-sided carry of "linear".
    p : float, default ``P_DEFAULT``
        The Lp exponent of the σ combination.
    scope_edges : numpy.ndarray or None, default None
        The edges the imputer may fill: a bool mask of length ``n_edges`` or a list of
        edge ids. At most one of ``scope_edges`` and ``scope_feed_id``.
    scope_feed_id : str or None, default None
        Restrict to the series that hold at least one observation of this feed.
    scope_times : list or None, default None
        Restrict the filled edges to these time labels.
    scope_valuations : list or None, default None
        Restrict the filled edges to these valuations.
    id : str or None, default None
        The provenance id; the class name when ``None``.

    Raises
    ------
    ValueError
        If both ``scope_edges`` and ``scope_feed_id`` are given.
    """

    def __init__(
        self,
        window: int = 5,
        method: Literal["linear", "locf", "nocb", "mean"] = "linear",
        min_obs: int = 1,
        gap_inflation: float = 1.0,
        window_before: Optional[int] = None,
        window_after:  Optional[int] = None,
        interpolate_only: bool = False,
        p: float = P_DEFAULT,
        scope_edges:      Optional[np.ndarray] = None,
        scope_feed_id:    Optional[str]        = None,
        scope_times:      Optional[list]       = None,
        scope_valuations: Optional[list]       = None,
        id:               Optional[str]        = None,
    ) -> None:
        self.id               = id or type(self).__name__
        self.window           = window
        self.method           = method
        self.min_obs          = min_obs
        self.gap_inflation    = gap_inflation
        self.wb               = window_before if window_before is not None else window
        self.wa               = window_after  if window_after  is not None else window
        self.interpolate_only = interpolate_only
        self.p                = float(p)

        if scope_edges is not None and scope_feed_id is not None:
            raise ValueError(
                "TimeImputer: pass at most one of scope_edges, scope_feed_id."
            )
        self._scope_feed_id    = scope_feed_id
        self._scope_times      = set(map(str, scope_times)) if scope_times else None
        self._scope_valuations = set(scope_valuations) if scope_valuations else None
        # scope_edges may be a bool mask (length = N_edges) or list of edge ids;
        # resolved to a bool mask lazily in attach_agg_result / impute.
        self._scope_edges_raw  = scope_edges
        self._scope_mask: Optional[np.ndarray] = None
        self._feed_obs_mask: Optional[np.ndarray] = None
        if scope_edges is not None:
            arr = np.asarray(scope_edges)
            if arr.dtype == bool:
                self._scope_mask = arr

    def attach(self, agg_result) -> None:
        """Resolve ``scope_feed_id`` against the aggregation result.

        The mask covers every edge whose (from_id, to_id, valuation) series contains
        at least one finite observation from the named feed, so NaN target slots in
        those series are still in scope and can receive LOCF/NOCB fills. It is
        applied in :meth:`impute`, where ``acc_struct.edge_index`` is available.

        Parameters
        ----------
        agg_result : AggregationResult
            The Stage-2 aggregation, with ``feed_ids`` and ``F``.

        Raises
        ------
        ValueError
            If ``scope_feed_id`` is not among the feeds of ``agg_result``.
        """
        if self._scope_feed_id is None:
            return
        feed_ids = list(getattr(agg_result, "feed_ids", []))
        if self._scope_feed_id not in feed_ids:
            raise ValueError(
                f"TimeImputer: scope_feed_id={self._scope_feed_id!r} not in "
                f"agg_result.feed_ids={feed_ids}"
            )
        self._feed_obs_mask = ~np.isnan(
            np.asarray(agg_result.F)[feed_ids.index(self._scope_feed_id), :]
        )

    def writer_scope(self, acc) -> np.ndarray:
        """Declare the edges the scope options admit.

        The scope is ``scope_edges`` (or the series of ``scope_feed_id``) ∩
        ``scope_valuations`` ∩ ``scope_times``; all edges when none is set.

        Parameters
        ----------
        acc : AccountingStructure
            The structure the imputer runs on.

        Returns
        -------
        numpy.ndarray
            Bool, shape ``(n_edges,)``.
        """
        cat = edge_catalog(acc)
        ei = cat.frame
        scope = np.ones(acc.n_edges, dtype=bool)
        mask = self._resolve_scope_mask(cat)
        if mask is not None:
            scope &= mask
        eid = ei["edge_id"].to_numpy(dtype=np.int64)
        if self._scope_valuations is not None:
            ok = np.isin(ei["valuation"].to_numpy(dtype=str),
                         list(self._scope_valuations))
            scope[eid[~ok]] = False
        if self._scope_times is not None:
            ok = np.isin(ei["time"].astype(str).to_numpy(), list(self._scope_times))
            scope[eid[~ok]] = False
        return scope

    def _resolve_scope_mask(self, cat) -> Optional[np.ndarray]:
        """The per-edge mask of ``scope_edges`` / ``scope_feed_id``; None when neither
        is set. Caches the ``scope_edges`` id-list form as a bool mask."""
        # Resolve scope_edges-as-int-list lazily (N_edges now known).
        if (
            self._scope_mask is None
            and self._scope_edges_raw is not None
            and self._scope_feed_id is None
        ):
            n_edges = int(cat.edge_ids.max()) + 1 if cat.edge_ids.size else 0
            mask = np.zeros(n_edges, dtype=bool)
            mask[np.asarray(self._scope_edges_raw, dtype=np.int64)] = True
            self._scope_mask = mask

        # Resolve scope_feed_id lazily — expand per-edge feed-observation
        # mask to "every edge whose series saw ≥1 observation from the feed",
        # so NaN target slots in those series are also in-scope.
        if self._scope_feed_id is not None and self._feed_obs_mask is not None:
            self._scope_mask = cat.series_any(self._feed_obs_mask)
        return self._scope_mask

    def impute(self, ledger, step: int, acc_struct) -> None:
        """Fill the gaps of each edge series from the observations around them.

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
        cat = edge_catalog(acc_struct)
        ei = cat.frame

        mask = self._resolve_scope_mask(cat)

        # scope_edges / scope_valuations drop entire edges (and their history)
        # from the series. scope_times is applied later — at the per-target
        # loop — so historical observations remain available as LOCF/NOCB
        # anchors when extrapolating into a scoped target year.
        keep = np.ones(cat.edge_ids.size, dtype=bool)
        if mask is not None:
            keep &= mask[cat.edge_ids]
        if self._scope_valuations is not None:
            keep &= np.isin(ei["valuation"].to_numpy(dtype=str),
                            list(self._scope_valuations))

        for s in cat.series(cat.edge_ids[keep]):
            ranks, eids = s.ranks.tolist(), s.edge_ids.tolist()

            for rank_target, e_id in zip(ranks, eids):
                if (self._scope_times is not None
                        and str(cat.times[rank_target]) not in self._scope_times):
                    continue
                if not np.isnan(f[e_id]):
                    continue

                self._fill_one(ledger, ranks, eids, rank_target, e_id, step)

    def _fill_one(
        self,
        ledger,
        ranks: list[int],
        eids: list[int],
        rank_target: int,
        e_id: int,
        step: int,
    ) -> None:
        f, sigma = ledger.f, ledger.sigma
        method = self.method

        # Collect known observations before and after within window
        before = [
            (t, e) for t, e in zip(ranks, eids)
            if t < rank_target and (rank_target - t) <= self.wb and not np.isnan(f[e])
        ]
        after = [
            (t, e) for t, e in zip(ranks, eids)
            if t > rank_target and (t - rank_target) <= self.wa and not np.isnan(f[e])
        ]

        f_val: Optional[float] = None
        s_val: Optional[float] = None
        src:   list[int]       = []
        wts:   list[float]     = []
        meth:  str             = method

        if method == "locf":
            if not before:
                return
            t_obs, s_id = before[-1]
            gap   = rank_target - t_obs
            f_val = float(f[s_id])
            s_val = float(sigma[s_id]) * self.gap_inflation ** gap
            src, wts, meth = [s_id], [1.0], "locf"

        elif method == "nocb":
            if not after:
                return
            t_obs, s_id = after[0]
            gap   = t_obs - rank_target
            f_val = float(f[s_id])
            s_val = float(sigma[s_id]) * self.gap_inflation ** gap
            src, wts, meth = [s_id], [1.0], "nocb"

        elif method == "mean":
            candidates = before + after
            if len(candidates) < self.min_obs:
                return
            n     = len(candidates)
            w     = 1.0 / n
            f_val = float(sum(w * f[eid] for _, eid in candidates))
            # σ_mean = ( Σ_i |w·σ_i|^p )^(1/p)
            s_val = lp_combine([w * sigma[eid] for _, eid in candidates], self.p)
            src   = [eid for _, eid in candidates]
            wts   = [w] * n
            meth  = "time_mean"

        else:  # linear
            if before and after:
                t_a, a_id = before[-1]
                t_b, b_id = after[0]
                gap  = t_b - t_a
                lam  = (rank_target - t_a) / gap
                f_val = float((1 - lam) * f[a_id] + lam * f[b_id])
                # σ_linear = ( |(1-λ)·σ_a|^p + |λ·σ_b|^p )^(1/p) · γ_0^gap
                s_val = lp_combine(
                    [(1 - lam) * sigma[a_id], lam * sigma[b_id]], self.p,
                ) * (self.gap_inflation ** gap)
                src, wts, meth = [a_id, b_id], [1 - lam, lam], "time_linear"
            elif self.interpolate_only:
                return
            elif before:
                t_obs, s_id = before[-1]
                gap   = rank_target - t_obs
                f_val = float(f[s_id])
                s_val = float(sigma[s_id]) * self.gap_inflation ** gap
                src, wts, meth = [s_id], [1.0], "time_linear"
            elif after:
                t_obs, s_id = after[0]
                gap   = t_obs - rank_target
                f_val = float(f[s_id])
                s_val = float(sigma[s_id]) * self.gap_inflation ** gap
                src, wts, meth = [s_id], [1.0], "time_linear"
            else:
                return

        if f_val is None:
            return

        ledger.write(e_id, f_val, s_val, step, meth, src, wts)


# -----------------------------------------------------------------------------
# Edge scope of a TimeImputer
# -----------------------------------------------------------------------------

def time_interp_scope(ei, same_region: bool, stock_sectors, logger):
    """Build the edge scope of a ``TimeImputer``.

    The scope is the same-region edges only (ADR 0026) when ``same_region``, and never
    a leg into one of ``stock_sectors`` (the stock-change sector labels, ADR 0040).

    Parameters
    ----------
    ei : pandas.DataFrame
        The expanded edge index.
    same_region : bool
        Restrict to edges whose two regions agree.
    stock_sectors : sequence of str
        The stock-change sector labels whose incoming legs are excluded.
    logger : logging.Logger
        Receives one info line per restriction.

    Returns
    -------
    numpy.ndarray or None
        A bool mask over the rows of ``ei``; ``None`` for no restriction.
    """
    scope = None
    if same_region:
        scope = (ei["region_from"].to_numpy() == ei["region_to"].to_numpy())
        logger.info("   time_interp scope: same-region edges only "
                    "(%d of %d; %d cross-region edges excluded, ADR 0026)",
                    int(scope.sum()), scope.size, int((~scope).sum()))
    if stock_sectors:
        # stock-change legs are never interpolated (ADR 0040)
        stock = ei["sector_to"].isin(stock_sectors).to_numpy()
        scope = (~stock) if scope is None else (scope & ~stock)
        logger.info("   time_interp scope: %d stock-change legs (%s) excluded "
                    "(ADR 0040)", int(stock.sum()), "/".join(stock_sectors))
    return scope
