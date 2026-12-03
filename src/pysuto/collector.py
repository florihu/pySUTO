"""
collector.py
============
FeedCollector  –  selects feeds from a FeedRegistry (``DataFeedRegistry`` in
                  production) and aligns their F_root / sigma_root vectors
                  onto the common root-edge index, then delegates to
                  AggregationMath for inverse-variance weighted aggregation.

Usage
-----
    collector = FeedCollector(registry=registry, acc_struct=acc)
    collector.select(["feed_a", "feed_b"])            # by feed_id (latest run)
    collector.select([("feed_a", "<run id>"),         # pin a specific run
                      "feed_b"])
    collector.select(["<run id>"])                    # bare run id also OK

    agg_result = collector.aggregate()
    # agg_result.f_agg    [N_r]       inverse-variance weighted mean
    # agg_result.sigma_agg[N_r]       combined uncertainty
    # agg_result.Omega    [N_f × N_r] provenance weight matrix
    # agg_result.coverage [N_r] bool  True where ≥1 feed covers the edge

Convention for "not covered"
-----------------------------
sigma_root = 0 in a result.npz means no source edge contributed to that
root edge.  The collector converts sigma_root = 0 to NaN so that
AggregationMath treats the entry as missing.  The corresponding F_root
entry is also set to NaN regardless of its stored value.

Near-zero suppression
---------------------
With ``min_flow_kt > 0`` an edge with 0 < |F_root| < ``min_flow_kt`` is treated as
not covered, except an observed zero (``observed_zero`` in the feed's result),
which is a report of 0 and stays covered.  One threshold serves both valuations:
it is read in the edge's own unit (kt for the gross valuation, kt CC for the
content valuation).
"""

from __future__ import annotations

from typing import Any, Dict, List, Protocol, Union

import numpy as np

from pysuto.agg import AggregationMath, AggregationResult
from pysuto.logging import get_logger
from pysuto.lp import P_DEFAULT

logger = get_logger("collector")


# =============================================================================
# FeedRegistry
# =============================================================================

class FeedRegistry(Protocol):
    """What ``FeedCollector`` needs of a feed registry; ``DataFeedRegistry`` satisfies it.

    ``key`` is a feed run id or an input feed id (the latest run wins). The members
    below are the contract; a protocol has no constructor of its own.

    Parameters
    ----------
    *args
        Ignored.
    **kwargs
        Ignored.
    """

    def resolve(self, key: str) -> Any:
        """Resolve ``key`` to its run.

        Parameters
        ----------
        key : str
            A feed run id or an input feed id.

        Returns
        -------
        object
            An object with ``run_id`` and ``run_dir``.

        Raises
        ------
        KeyError
            If no run matches ``key``; the message lists the known input feed ids.
        """
        ...

    def load_result(self, key: str) -> Dict[str, np.ndarray]:
        """Load the run's ``result.npz``.

        Parameters
        ----------
        key : str
            A feed run id or an input feed id.

        Returns
        -------
        dict of str to numpy.ndarray
            The stored arrays: ``F_root``, ``sigma_root``, optionally ``observed_zero``.

        Raises
        ------
        KeyError
            If no run matches ``key``.
        FileNotFoundError
            If the run has no ``result.npz``.
        """
        ...

    def load_sidecar(self, key: str) -> dict:
        """Load the run's ``metadata.json``.

        Parameters
        ----------
        key : str
            A feed run id or an input feed id.

        Returns
        -------
        dict
            The sidecar; ``parents.inputs.feed.id`` names the input feed.

        Raises
        ------
        KeyError
            If no run matches ``key``.
        FileNotFoundError
            If the run has no sidecar.
        """
        ...


# =============================================================================
# FeedCollector
# =============================================================================

class FeedCollector:
    """Load a selection of feeds and align them into [N_f × N_r] matrices.

    The ``F_root`` / ``sigma_root`` vectors of the selected feeds are stacked on the
    root-edge axis; ``aggregate`` then delegates to ``AggregationMath``.

    Parameters
    ----------
    registry : FeedRegistry
        The feed registry (``DataFeedRegistry`` with its index loaded).
    acc_struct : AccountingStructure
        The structure whose ``edge_index`` defines the N_r axis.
    min_flow_kt : float, default 0.0
        With a value above 0, an edge with ``0 < |F_root| < min_flow_kt`` is treated
        as not covered, except an observed zero.
    """

    def __init__(self, registry: FeedRegistry, acc_struct,
                 min_flow_kt: float = 0.0) -> None:
        self._registry    = registry
        self._acc_struct  = acc_struct
        # Resolution keys passed to registry.load_result(); each is either
        # a bare feed_run_id or a feed_id (latest run wins).
        self._lookup_keys: List[str] = []
        # Display-friendly per-feed labels for log/aggregation provenance.
        self._feed_ids:    List[str] = []
        self._min_flow_kt = min_flow_kt
        # Resolved provenance triples, populated by select().
        # Read by ImputationRunRegistry.register() to snapshot feed provenance.
        self.selected: List[dict] = []

    @property
    def feed_ids(self) -> List[str]:
        """The selected feeds' labels, in selection order (empty before ``select``)."""
        return list(self._feed_ids)

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def select(
        self,
        feed_ids: List[Union[str, tuple]],
    ) -> "FeedCollector":
        """Specify which feed runs to collect.

        Parameters
        ----------
        feed_ids : list of str or tuple
            Each entry is either an input feed-id string (the latest registered run
            wins), a bare ``run_id`` string (that exact run is loaded) or an
            ``(input_feed_id, run_id)`` tuple (the pinned run for that feed).

        Returns
        -------
        FeedCollector
            ``self``, so that calls can be chained.

        Raises
        ------
        KeyError
            If the registry resolves no run for an entry.
        FileNotFoundError
            If a resolved run has no sidecar.
        """
        lookup_keys: List[str] = []
        feed_ids_resolved: List[str] = []
        triples:  List[dict] = []
        for item in feed_ids:
            if isinstance(item, tuple):
                fid    = item[0]
                pinned = item[1] if len(item) > 1 else None
                key    = pinned if pinned is not None else fid
            else:
                fid    = item
                pinned = None
                key    = item
            entry         = self._registry.resolve(key)
            registry_path = entry.run_dir
            run_id        = entry.run_id
            # The input-feed-id comes from the sidecar (the run-id does not embed
            # it); a run without a readable sidecar raises.
            sidecar     = self._registry.load_sidecar(key)
            feed_id_lab = (sidecar.get("parents", {})
                                  .get("inputs", {})
                                  .get("feed", {})
                                  .get("id")) or fid
            lookup_keys.append(key)
            feed_ids_resolved.append(feed_id_lab)
            triples.append({
                "feed_id":       feed_id_lab,
                "feed_run_id":   run_id,
                "registry_path": registry_path,
            })
        self._lookup_keys = lookup_keys
        self._feed_ids    = feed_ids_resolved
        self.selected     = triples
        logger.info("selected %d feed(s): %s", len(lookup_keys), feed_ids_resolved)
        return self

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Load F_root and sigma_root for every selected feed and stack into
        [N_f × N_r] matrices with NaN where a feed does not cover an edge.

        Returns
        -------
        F     : [N_f × N_r]  float64, NaN = not covered
        Sigma : [N_f × N_r]  float64, NaN = not covered
        """
        N_r = len(self._acc_struct.edge_index)
        N_f = len(self._lookup_keys)

        F     = np.full((N_f, N_r), np.nan, dtype=float)
        Sigma = np.full((N_f, N_r), np.nan, dtype=float)

        for k, (key, fid) in enumerate(zip(self._lookup_keys, self._feed_ids)):
            res     = self._registry.load_result(key)
            f_k     = res["F_root"].astype(float)
            sigma_k = res["sigma_root"].astype(float)

            # sigma_root = 0 → no source edge contributed → not covered
            covered = sigma_k > 0
            # an observed zero (#76) is a report of 0, not a near-zero flow
            obs_zero = np.asarray(res.get("observed_zero", np.zeros(len(f_k))),
                                  dtype=bool)
            if self._min_flow_kt > 0:
                below = covered & ~obs_zero & (np.abs(f_k) < self._min_flow_kt)
                covered &= ~below
                if below.any():
                    logger.info(
                        "'%s': suppressed %d near-zero edges (|f| < %.4g kt)",
                        fid, int(below.sum()), self._min_flow_kt,
                    )
            F[k, covered]     = f_k[covered]
            Sigma[k, covered] = sigma_k[covered]

            logger.debug(
                "loaded '%s': %d / %d edges covered",
                fid, int(covered.sum()), N_r,
            )

        return F, Sigma

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def aggregate(self, p: float = P_DEFAULT) -> AggregationResult:
        """Align the selected feeds and aggregate them by inverse variance.

        The σ propagation is an Lp power mean.

        Parameters
        ----------
        p : float, default ``P_DEFAULT``
            Power-mean exponent for ``σ_agg``.

        Returns
        -------
        AggregationResult
            ``f_agg``, ``sigma_agg``, ``Omega``, ``F``, ``Sigma`` and ``coverage``.

        Raises
        ------
        RuntimeError
            If ``select`` has not been called.
        """
        if not self._lookup_keys:
            raise RuntimeError("No feeds selected. Call select() first.")

        logger.info("starting aggregation for feeds: %s (p=%.2f)", self._feed_ids, p)
        F, Sigma = self._load_arrays()
        return AggregationMath.run(F, Sigma, self._feed_ids, p=p)
