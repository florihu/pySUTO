"""
engine.py
=========
``ImputationEngine`` — orchestrator that runs registered imputers in
registration order and stamps the resulting log + metadata onto the
``AggregationResult``. Includes the two log-shape dataclasses
(:class:`ImputationLog`, :class:`ImputationMetadata`).
"""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd

from pysuto.agg import AggregationResult
from pysuto.logging import get_logger
from pysuto.lp import P_DEFAULT
from pysuto.relation.edge_catalog import edge_catalog

from .base import BaseImputer
from .flat_prior import FlatPriorImputer
from .ledger import PriorLedger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# ImputationLog
# ---------------------------------------------------------------------------

class ImputationLog:
    """
    Provenance table for every imputed edge.

    Each entry is a dict with keys:
        edge_id, step, method, source_edges, coefficients,
        f_before, f_after, sigma_before, sigma_after,
        description, param_id, relaxed, assumed_absent

    ``relaxed`` marks a NetworkImputer relaxed recipe close (ADR 0010) and
    ``assumed_absent`` lists the primary edges (int64 ids) that close counted as 0;
    every other row carries ``False`` and ``[]``.
    """

    _COLS = [
        "edge_id", "step", "imputer_id", "pass", "method",
        "source_edges", "coefficients",
        "f_before", "f_after", "sigma_before", "sigma_after",
        "description", "param_id", "relaxed", "assumed_absent",
    ]

    def __init__(self) -> None:
        self._entries: list[dict] = []

    def append(self, entry: dict) -> None:
        """Append one entry.

        Parameters
        ----------
        entry : dict
            The entry, with the keys named in the class docstring.
        """
        self._entries.append(entry)

    def extend(self, entries: list[dict]) -> None:
        """Append several entries.

        Parameters
        ----------
        entries : list of dict
            The entries, with the keys named in the class docstring.
        """
        self._entries.extend(entries)

    def as_dataframe(self) -> pd.DataFrame:
        """Return the log as a table.

        Returns
        -------
        pandas.DataFrame
            One row per entry.
        """
        return pd.DataFrame(self._entries, columns=self._COLS)

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"ImputationLog({len(self._entries)} entries)"


# ---------------------------------------------------------------------------
# ImputationMetadata
# ---------------------------------------------------------------------------

class ImputationMetadata:
    """Run-level summary: one record per imputer step."""

    _COLS = [
        "run_timestamp", "step", "imputer_id", "pass", "imputer_type",
        "input_paths", "elapsed_seconds", "edges_filled",
        "edges_missing_after", "pct_additionally_filled", "config",
    ]

    def __init__(self) -> None:
        self._records: list[dict] = []

    def append(self, record: dict) -> None:
        """Append the record of one step.

        Parameters
        ----------
        record : dict
            The record of the step.
        """
        self._records.append(record)

    def as_dataframe(self) -> pd.DataFrame:
        """Return the records as a table.

        Returns
        -------
        pandas.DataFrame
            One row per step.
        """
        return pd.DataFrame(self._records, columns=self._COLS)

    def __len__(self) -> int:
        return len(self._records)

    def __repr__(self) -> str:
        return f"ImputationMetadata({len(self._records)} steps)"

# ---------------------------------------------------------------------------
# ImputationEngine
# ---------------------------------------------------------------------------

class ImputationEngine:
    """
    Runs imputers in two phases:

    1. **Cascade** (registered via :meth:`register_cascade`) — iterated to a
       fixpoint: the whole group is re-run until a full sweep fills no new
       edges (or ``max_iter`` is hit). Lets a value derived at one
       metallurgical stage propagate to the next on the following pass.
    2. **Terminal** (registered via :meth:`register`) — run once each, in
       registration order, after the cascade converges.

    Each step receives the state (f, σ) left by the previous step and stops
    early if no missing edges remain. Every fill is stamped with the
    imputer's ``id`` and the cascade ``pass`` number (None for terminals) in
    both the ImputationLog and the per-step metadata.

    Every write goes through one :class:`~pysuto.impute.ledger.PriorLedger`, which
    enforces no-overwrite, each imputer's declared writer scope and the edge bounds at
    write time.
    ``strict_scope=True`` raises :class:`~pysuto.impute.ledger.ScopeError` on an
    out-of-scope write (tests); the default logs it at WARNING and drops it.

    Parameters
    ----------
    acc_struct : AccountingStructure
        The structure the imputers run on.
    strict_scope : bool, default False
        Raise on an out-of-scope write instead of dropping it.
    p : float, default ``P_DEFAULT``
        The Lp exponent with which the ledger widens σ to the gap of a clipped write;
        the case's ``P_PROP``.
    """

    def __init__(self, acc_struct, strict_scope: bool = False,
                 p: float = P_DEFAULT) -> None:
        self._p = float(p)
        self._acc_struct = acc_struct
        self._strict_scope = bool(strict_scope)
        self._imputers: list[BaseImputer] = []       # terminal (run once)
        self._cascade:  list[BaseImputer] = []       # iterated to fixpoint
        self._cascade_max_iter: int = 1
        self._step: int = 0                          # running committed step id

    @property
    def imputers(self) -> list[BaseImputer]:
        """Read-only view of every registered imputer (cascade then terminal)."""
        return list(self._cascade) + list(self._imputers)

    def register(self, imputer: BaseImputer) -> None:
        """Register a terminal imputer (run once, after the cascade).

        Parameters
        ----------
        imputer : BaseImputer
            The imputer; its ``prepare`` runs here.
        """
        imputer.prepare(self._acc_struct)
        self._imputers.append(imputer)

    def register_cascade(self, imputers: list[BaseImputer], max_iter: int = 10) -> None:
        """Register the cascade group, iterated together to a fixpoint.

        The group is re-run in order until a complete sweep fills zero new
        edges, capped at ``max_iter`` passes (fills are monotone, so the loop
        always terminates).

        Parameters
        ----------
        imputers : list of BaseImputer
            The cascade group, in run order; each ``prepare`` runs here.
        max_iter : int, default 10
            The cap on passes.
        """
        for imp in imputers:
            imp.prepare(self._acc_struct)
            self._cascade.append(imp)
        self._cascade_max_iter = int(max_iter)

    def run(self, agg_result: AggregationResult) -> AggregationResult:
        """Run the cascade, then the terminal imputers, on an aggregation result.

        Parameters
        ----------
        agg_result : AggregationResult
            The Stage-2 aggregation; it is updated in place.

        Returns
        -------
        AggregationResult
            ``agg_result`` with the filled ``f_agg`` and ``sigma_agg``, the
            imputation log and metadata, and the ``flat_prior`` mask.
        """
        f     = agg_result.f_agg.copy()
        sigma = agg_result.sigma_agg.copy()
        ledger = PriorLedger(f, sigma, self._acc_struct.bounds,
                             strict_scope=self._strict_scope,
                             edge_label=self._edge_label, p=self._p)
        log   = ImputationLog()
        meta  = ImputationMetadata()
        run_ts = datetime.now().isoformat(timespec="seconds")
        n_total = len(f)
        self._step = 0
        self._flat_prior = np.zeros(n_total, dtype=bool)

        # ── Phase 1: cascade to fixpoint ────────────────────────────────────
        converged = False
        for pass_no in range(1, self._cascade_max_iter + 1):
            if int(np.isnan(f).sum()) == 0:
                converged = True
                break
            missing_before_pass = int(np.isnan(f).sum())
            log_len = len(log)
            meta_len = len(meta)
            step_before = self._step
            for imputer in self._cascade:
                if int(np.isnan(f).sum()) == 0:
                    break
                self._run_one(imputer, pass_no, ledger, agg_result,
                              log, meta, n_total, run_ts)
            if int(np.isnan(f).sum()) == missing_before_pass:
                # Dead pass: a full sweep filled nothing new → fixpoint reached.
                # Discard its (all zero-fill) records so provenance stays clean.
                logger.info(
                    "pass %d filled nothing: its steps %d-%d are discarded, the "
                    "committed steps end at %d",
                    pass_no, step_before, self._step - 1, step_before - 1)
                del log._entries[log_len:]
                del meta._records[meta_len:]
                self._step = step_before
                converged = True
                break
        if not converged and self._cascade and int(np.isnan(f).sum()) > 0:
            logger.warning(
                "cascade hit max_iter=%d without reaching a fixpoint; "
                "%d edges still missing",
                self._cascade_max_iter, int(np.isnan(f).sum()),
            )

        # ── Phase 2: terminal imputers, once each ───────────────────────────
        for imputer in self._imputers:
            if int(np.isnan(f).sum()) == 0:
                logger.info("step %d: no missing edges — stopping early", self._step)
                break
            self._run_one(imputer, None, ledger, agg_result,
                          log, meta, n_total, run_ts)

        agg_result.f_agg               = f
        agg_result.sigma_agg           = sigma
        agg_result.imputation_log      = log
        agg_result.imputation_metadata = meta
        agg_result.flat_prior          = self._flat_prior
        return agg_result

    def _edge_label(self, e: int) -> str:
        """The edge's ``from[..]→to[..], t, valuation`` text in a clip warning."""
        k = edge_catalog(self._acc_struct).key_of(e)
        return (f"{k.sector_from}[{k.region_from}]→{k.sector_to}[{k.region_to}], "
                f"t={k.time}, {k.valuation}")

    def _run_one(
        self, imputer, pass_no, ledger, agg_result, log, meta, n_total, run_ts,
    ) -> None:
        """Run one imputer once: impute (the ledger clips), log + record."""
        step = self._step
        f = ledger.f
        missing = np.isnan(f)
        n_missing_before = int(missing.sum())
        cov_before = (n_total - n_missing_before) / n_total

        # Hand the (read-only) aggregation context to the imputer; FlatPriorImputer
        # uses it to read per-edge coverage for density-aware CV, TimeImputer to
        # resolve its feed scope. The scope is read after attach for that reason.
        imputer.attach(agg_result)
        ledger.open(imputer.id, pass_no, imputer.writer_scope(self._acc_struct),
                    last_resort=isinstance(imputer, FlatPriorImputer))

        t0 = time.perf_counter()
        imputer.impute(ledger, step, self._acc_struct)
        elapsed = time.perf_counter() - t0
        entries = ledger.close()
        log.extend(entries)
        if isinstance(imputer, FlatPriorImputer):
            # Relation provenance: the edges the last-resort imputer filled.
            self._flat_prior[[e["edge_id"] for e in entries]] = True

        n_missing_after = int(np.isnan(f).sum())
        n_filled = n_missing_before - n_missing_after
        cov_after = (n_total - n_missing_after) / n_total
        logger.info(
            "step %d [%s pass %s] (%s): filled %d edges  →  "
            "coverage %.1f%% → %.1f%%  (△+%.1f%%)",
            step, imputer.id, pass_no if pass_no is not None else "-",
            type(imputer).__name__, n_filled,
            100 * cov_before, 100 * cov_after, 100 * (cov_after - cov_before),
        )
        meta.append({
            "run_timestamp": run_ts,
            "step": step,
            "imputer_id": imputer.id,
            "pass": pass_no,
            "imputer_type": type(imputer).__name__,
            "input_paths": "; ".join(imputer.source_paths),
            "elapsed_seconds": round(elapsed, 4),
            "edges_filled": n_filled,
            "edges_missing_after": n_missing_after,
            "pct_additionally_filled": round(100 * n_filled / n_total, 2),
            "config": imputer.config(),
        })
        self._step += 1
