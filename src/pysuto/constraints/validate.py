"""
validate.py
===========
The Stage 3 build-time checks. :func:`validate` and :func:`validate_ratio_bounds` raise on
an impossible state and never log; :func:`report` logs counts and advisory warnings and
never raises (build-time validation raises, it never clips, coerces or fills).

* :func:`validate_ratio_bounds` — hard ratio bounds that intersect to the empty set.
* :func:`validate` — G width and columns, σ_c of hard and soft rows in every year,
  ``u >= l``, unit coherence of every row (:class:`ConstraintUnitMixingError`).
* :func:`report` — type breakdown, the mass-balance row count against the topology and the
  per-year uniformity of the ratio rows; a ratio template legitimately expands to a
  different row count in a year whose feed covers fewer edges, so those only warn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from pysuto.logging import get_logger
from pysuto.relation.structure import node_balances

from .naming import SENSE_LE, TYPE_MASSBAL, TYPE_RATIO, soft_row_mask
from .run import ConstraintRun

_log = get_logger(__name__)


# G rows of these types are allowed to span multiple valuations (ratio rows
# bridge Mass<->CC via a Cu-grade coefficient r). Every other type must
# contain edges of exactly one valuation — the structural unit-coherence
# guarantee on which the σ-weighted QP relies.
MIXED_VALUATION_OK = frozenset({TYPE_RATIO})


class ConstraintUnitMixingError(ValueError):
    """Raised when a G row of a non-whitelisted type mixes valuations."""


def validate_ratio_bounds(G: sp.spmatrix, row_meta: pd.DataFrame) -> None:
    """Reject hard ratio bounds that pin an edge-pair to an empty interval.

    Each per-pair hard ``ratio``/``nonneg`` row encodes one side of a band on
    ``R = num/den`` (``Gx ≤ 0``): a ``+1`` on the numerator with ``-hi`` on the
    denominator means ``R ≤ hi``; a ``-1`` with ``+lo`` means ``R ≥ lo``. When
    several params bound the *same* ``(num, den)`` pair (e.g. two scrap conc
    "classes"), the effective band is ``[max(lo), min(hi)]``; if that is empty
    the only feasible flow is 0 — a silent collapse. Catch it at build time.
    Scoped to per-pair (2-nonzero) rows; set-scoped (``agg``) rows are skipped.
    """
    if not len(row_meta):
        return
    mask = (
        (row_meta["type"].to_numpy() == "ratio")
        & (row_meta["sense"].to_numpy() == SENSE_LE)
        & row_meta["is_hard"].to_numpy()
    )
    rows = np.where(mask)[0]
    if rows.size == 0:
        return
    G_csr = G.tocsr() if not sp.isspmatrix_csr(G) else G
    variant = row_meta["variant"].to_numpy()
    # (num_edge, den_edge) -> [lo, hi, set(variants)]
    bands: dict[tuple[int, int], list] = {}
    for ri in rows:
        cols = G_csr.indices[G_csr.indptr[ri]: G_csr.indptr[ri + 1]]
        vals = G_csr.data[G_csr.indptr[ri]: G_csr.indptr[ri + 1]]
        if cols.size != 2:
            continue  # set-scoped / pooled row — out of scope
        # numerator carries the ±1; denominator carries ∓bound
        if np.isclose(abs(vals[0]), 1.0):
            (num, cnum), (den, cden) = (cols[0], vals[0]), (cols[1], vals[1])
        elif np.isclose(abs(vals[1]), 1.0):
            (num, cnum), (den, cden) = (cols[1], vals[1]), (cols[0], vals[0])
        else:
            continue
        key = (int(num), int(den))
        b = bands.setdefault(key, [-np.inf, np.inf, set()])
        if cnum > 0:                       # R ≤ hi
            b[1] = min(b[1], -cden)
        else:                              # R ≥ lo
            b[0] = max(b[0], cden)
        b[2].add(str(variant[ri]))
    empty = {k: v for k, v in bands.items() if v[0] > v[1] + 1e-12}
    if empty:
        ex = list(empty.items())[:5]
        detail = "; ".join(
            f"edges(num={k[0]},den={k[1]}) band=[{v[0]:.4g},{v[1]:.4g}] "
            f"from {sorted(v[2])}"
            for k, v in ex
        )
        raise ValueError(
            f"validate_ratio_bounds: {len(empty)} edge-pair(s) carry hard ratio "
            f"bounds with an empty interval (lo>hi) → those flows are pinned to 0. "
            f"First offenders: {detail}"
        )


def validate(cr: ConstraintRun, acc) -> None:
    """Validate a completed ConstraintRun against its accounting structure ``acc``.

    Raises ``ValueError`` on an impossible state (a G whose width is not the edge count
    or that references a column outside it; a hard row with σ_c ≠ 0 or a soft row with
    σ_c ≤ 0 or non-finite in any year, which the solver would read as hard or break on; a
    flow with ``u < l``) and :class:`ConstraintUnitMixingError` on a mixed-valuation row.
    """
    rm = cr.row_meta

    # 1. G column count matches n_edges
    if cr.G.shape[1] != acc.n_edges:
        raise ValueError(
            f"constraint check: G.shape[1]={cr.G.shape[1]} != n_edges={acc.n_edges}")

    # 2. G column references all in bounds
    if cr.G.nnz > 0:
        max_col = int(cr.G.indices.max())
        if max_col >= acc.n_edges:
            raise ValueError(
                f"constraint check: G references edge {max_col} >= n_edges "
                f"{acc.n_edges}")

    # 3. σ_c in every year: a hard row carries 0 (the solver never reads it), a soft
    # row a finite positive σ_c — a soft σ_c = 0 would be a hard row in the solver.
    if len(rm) and cr.timestep_data:
        hard_mask = rm["is_hard"].to_numpy().astype(bool)
        for t_label, td in cr.timestep_data.items():
            sc = td["sigma_c"]
            if np.any(sc[hard_mask] != 0.0):
                raise ValueError(
                    f"constraint check: {int((sc[hard_mask] != 0.0).sum())} hard "
                    f"row(s) have σ_c != 0 at t={t_label}")
            bad_soft = ~(np.isfinite(sc[~hard_mask]) & (sc[~hard_mask] > 0.0))
            if bad_soft.any():
                ids = rm["constraint_id"].to_numpy()[~hard_mask][bad_soft]
                raise ValueError(
                    f"constraint check: {int(bad_soft.sum())} soft row(s) have "
                    f"σ_c <= 0 or non-finite at t={t_label} (the solver would "
                    f"treat them as hard); first constraint_ids: {ids[:5].tolist()}")

    # 4. u >= l for all edges
    bad_bounds = int(np.sum(cr.u < cr.l))
    if bad_bounds:
        raise ValueError(f"constraint check: {bad_bounds} edges have u < l")

    # 5. Unit coherence: no G row outside the whitelist may mix valuations.
    if cr.G.nnz > 0 and "type" in rm.columns:
        edge_val = acc.edge_index["valuation"].values
        types_arr = rm["type"].to_numpy()
        G_csr = cr.G.tocsr()
        for row_id in range(G_csr.shape[0]):
            if types_arr[row_id] in MIXED_VALUATION_OK:
                continue
            cols = G_csr.indices[G_csr.indptr[row_id]: G_csr.indptr[row_id + 1]]
            if cols.size == 0:
                continue
            row_vals = set(edge_val[cols].tolist())
            if len(row_vals) > 1:
                cid = rm.iloc[row_id]["constraint_id"]
                raise ConstraintUnitMixingError(
                    f"G row {row_id} (type={types_arr[row_id]!r}, "
                    f"constraint_id={cid!r}) mixes valuations {sorted(row_vals)}. "
                    f"Every sum / massbal row must contain edges of "
                    f"exactly one valuation."
                )


def report(cr: ConstraintRun, acc) -> int:
    """Log the shape of a validated ConstraintRun and return the number of advisory
    warnings. Never raises: the mass-balance row count and the per-year uniformity of the
    ratio rows are advisory, because a ratio template legitimately expands to a different
    row count in a year whose feed covers fewer edges."""
    rm = cr.row_meta
    n_warn = 0

    _log.info("CHECK OK: G.shape = (%d rows, %d edges)", cr.G.shape[0], cr.G.shape[1])

    # Constraint type breakdown
    type_counts = rm["type"].value_counts() if len(rm) > 0 else pd.Series(dtype=np.int64)
    _log.info("Constraint type breakdown:\n%s",
              type_counts.to_string() if len(type_counts) else "  (empty)")

    # Expected mass_balance row count: one per (balanced_node × time × valuation)
    expected_mb = sum(len(node_balances(acc, valuation)) for valuation in acc.valuation)
    actual_mb = int(type_counts.get(TYPE_MASSBAL, 0))
    if actual_mb == expected_mb:
        _log.info("CHECK OK: mass_balance rows = %d (matches expected)", actual_mb)
    else:
        _log.warning(
            "CHECK WARN: mass_balance rows = %d, expected %d from topology",
            actual_mb, expected_mb,
        )
        n_warn += 1

    # Ratio rows expected uniform across years. Each ratio template
    # (soft ratio_eq → soft eq, hard ratio_bound → hard le) in the
    # params CSV expands to one row per matching (time, valuation), so
    # totals should split evenly across the timesteps in scope. A
    # non-uniform breakdown means some year is missing rows (often: source
    # feed has no coverage that year), which is the same class of bug that
    # motivates per-t deactivation. Both collapse to type=="ratio"; the
    # sense (with is_hard) separates eq (soft) from bound (le).
    n_years_expected = len(list(acc.time_range))
    for type_name, kind in (("ratio_eq", "soft_eq"), ("ratio_bound", "le")):
        if len(rm):
            kind_mask = soft_row_mask(rm) if kind == "soft_eq" \
                else rm["sense"].to_numpy() == SENSE_LE
            type_mask = (rm["type"].to_numpy() == TYPE_RATIO) & kind_mask
        else:
            type_mask = np.array([], dtype=bool)
        n_type = int(type_mask.sum())
        if n_type == 0 or n_years_expected == 0:
            continue
        per_year = (
            rm.loc[type_mask, "time"].astype(str).value_counts().to_dict()
        )
        expected_years = {str(t) for t in acc.time_range}
        missing_years  = sorted(expected_years - set(per_year))
        extra_years    = sorted(set(per_year) - expected_years)

        if n_type % n_years_expected != 0:
            _log.warning(
                "CHECK WARN: %s rows = %d not evenly divisible by %d years "
                "(per-year: %s)",
                type_name, n_type, n_years_expected,
                {t: per_year[t] for t in sorted(per_year)},
            )
            n_warn += 1
            continue

        expected_per_year = n_type // n_years_expected
        bad_years = {
            t: c for t, c in per_year.items() if c != expected_per_year
        }
        if not bad_years and not missing_years and not extra_years:
            _log.info(
                "CHECK OK: %s rows = %d (%d/year uniform across %d years)",
                type_name, n_type, expected_per_year, n_years_expected,
            )
        else:
            _log.warning(
                "CHECK WARN: %s rows = %d non-uniform across years. "
                "Expected %d/year. Missing: %s. Extra: %s. Off-count: %s",
                type_name, n_type, expected_per_year,
                missing_years or "none",
                extra_years or "none",
                {t: c for t, c in sorted(bad_years.items())} or "none",
            )
            n_warn += 1

    _log.info("Constraint check passed (%d advisory warning%s)", n_warn,
              "" if n_warn == 1 else "s")
    return n_warn
