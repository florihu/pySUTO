"""
psut.py
=======
Stage 6 — the physical supply-use table (PSUT), tidy-canonical.

A :class:`PSUT` is the solved edge vector ``a*`` of one or more periods carried
as a **tidy edge table** — one row per directed edge per (period, valuation),
every row classified into a PSUT **block** — together with the node label
universe of the accounting structure it came from. The block matrices are
pivot *views* of that table, reindexed onto the node universe so their labels
are identical across periods (ADR 0037).

The blocks ``S U Y E O P W`` (PIOLab / ADR 0007) are read off the endpoint
entity kinds and, for the boundary blocks, the ``SB`` node's boundary role
(``acc.boundary_roles``, ADR 0034); :mod:`pysuto.blocks` holds that taxonomy
and the pivot that builds the views.

Every admissible edge lands in exactly one block; an edge outside this table
is an error, never a silent omission. The node universe carries each SB node's
role in a ``role`` column, so a persisted PSUT labels its boundary views without
the accounting structure.

The table carries **every** valuation of the structure; ``primary`` (default:
the content valuation) is the valuation the views default to, and
:meth:`PSUT.realized_conc` is the ratio of two valuations from the same table.

Construction contract
---------------------
* :meth:`PSUT.from_opt_run` — from a persisted optimiser run; resolves the
  accounting structure through provenance (opt sidecar → const sidecar →
  ``acc`` id) and loads every timestep of the run unless told otherwise.
* :meth:`PSUT.from_results` — in-memory handoff from
  ``dict[timestep, OptimResultsLike]``; a year-local ``F_opt`` is mapped to
  global edge ids through ``cols_t``.

Time is a column of the table, never aggregated: :meth:`PSUT.periods`,
:meth:`PSUT.latest` and :meth:`PSUT.at` select it. Region/sector
**aggregation** is a pushforward on the table (:meth:`PSUT.aggregate`):
one concordance map per dimension applied to both facets, then a sum
over every key column — ``period``, ``valuation``, ``block`` and the entity
kinds never merge; ``keep_crossings=True`` stamps ``region_crossed`` before
the relabel so the realized traded share survives a World collapse.
Persistence lives in :class:`pysuto.registry.PsutRunRegistry`; the supply-use
Sankey is :meth:`PSUT.sankey`, a thin delegate to :mod:`pysuto.diag.psut`;
the input-output side is :meth:`PSUT.to_piot` (:mod:`pysuto.piot`).
"""
from __future__ import annotations

from typing import Mapping, Optional, Protocol, Sequence

import numpy as np
import pandas as pd

from . import acc_store
from .acc import EDGE_UNIVERSE_ROLE_KEYS, AccountingStructure, boundary_role_values
from .acc_store import check_built_acc
from .blocks import BLOCK_AXES, BLOCKS, axis_labels, classify_blocks, pivot
from .input_registry import InputRegistry
from .layout import DataLayout
from .logging import get_logger
from .registry import ConstraintRunRegistry, OptimRunRegistry
from .tidyview import Provenance, TidyView

logger = get_logger("pysuto.psut")


class OptimResultsLike(Protocol):
    """The three attributes a solver result must expose to build a PSUT.

    Satisfied by :class:`pysuto.solver.OptimResult`; the PSUT never reads its
    other fields. ``cols_t`` holds the global edge id of every ``F_opt`` entry.
    A protocol is a type, not constructed: it takes no arguments.

    Parameters
    ----------
    *args
        Unused.
    **kwargs
        Unused.

    Attributes
    ----------
    timestep : str
        The period label of the result.
    F_opt : numpy.ndarray
        The solved edge values of the period.
    cols_t : numpy.ndarray
        The global edge id of every ``F_opt`` entry.
    """

    timestep: str
    F_opt:    np.ndarray
    cols_t:   np.ndarray


_TABLE_COLUMNS = [
    "period", "valuation", "block", "edge_id",
    "from_region", "from_sector", "from_entity",
    "to_region", "to_sector", "to_entity",
    "val",
]

# ``role``: an SB node's boundary role value; None on a Process or Flow node.
_NODE_COLUMNS = ["sector", "entity", "region", "entity_sub", "role"]


def _unclassified_report(edge_meta: pd.DataFrame, block: pd.Series, roles: dict) -> str:
    bad  = edge_meta[block.isna().to_numpy()].copy()
    bad["from_role"] = boundary_role_values(roles, bad["from_sector"])
    bad["to_role"]   = boundary_role_values(roles, bad["to_sector"])
    cols = ["from_entity", "from_role", "to_entity", "to_role"]
    counts = bad.groupby(cols, dropna=False).size()
    return "; ".join(f"{tuple(k) if isinstance(k, tuple) else (k,)}: {n} edge(s)"
                     for k, n in counts.items())


def _period_values(res: OptimResultsLike, positions: np.ndarray) -> np.ndarray:
    """Solved values of the edges at global ``positions`` for one result.

    A non-finite ``F_opt`` raises: every downstream pivot and ``groupby`` sum reads
    a NaN as 0, but NaN means "not covered", never 0."""
    F = np.asarray(res.F_opt, dtype=float)
    if not np.isfinite(F).all():
        raise ValueError(
            f"timestep {res.timestep!r}: F_opt has {int((~np.isfinite(F)).sum())} "
            f"non-finite entries"
        )
    cols = np.asarray(res.cols_t)
    if cols.shape[0] != F.shape[0]:
        raise ValueError(
            f"timestep {res.timestep!r}: F_opt ({F.shape[0]}) and cols_t "
            f"({cols.shape[0]}) differ in length"
        )
    where = pd.Index(cols).get_indexer(positions)
    if (where < 0).any():
        raise ValueError(
            f"timestep {res.timestep!r}: {int((where < 0).sum())} of its "
            f"{len(positions)} edges are not covered by cols_t"
        )
    return F[where]


class PSUT(TidyView):
    """Tidy physical supply-use table over one or more periods, every valuation.

    Parameters
    ----------
    table : pandas.DataFrame
        The tidy edge table (see ``Attributes``).
    nodes : pandas.DataFrame
        The node universe the block views are labelled from.
    valuations : sequence of str
        Every valuation in the table.
    primary : str
        The valuation the views default to; one of ``valuations``.
    valuation_units : dict, optional
        ``{valuation: unit label}``.
    provenance : Provenance, optional
        The lineage; an empty record when omitted.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per (period, edge): ``period, valuation, block, edge_id,
        from_region, from_sector, from_entity, to_region, to_sector, to_entity,
        val``. ``edge_id`` is the global edge id of the accounting structure.
    nodes : pandas.DataFrame
        The node universe (``sector, entity, region, entity_sub, role``) the
        block views are labelled from.
    valuations, primary, valuation_units, provenance
        The :class:`~pysuto.tidyview.TidyView` attributes; ``provenance`` is the
        :class:`~pysuto.tidyview.Provenance` (``acc_id``, ``acc_ref``,
        ``opt_run_id``, ``const_run_id``, ``aggregation``, which also read
        through the view). ``acc_ref`` is the acc input entry the const run names
        (restored by :meth:`~pysuto.registry.PsutRunRegistry.load` from the sidecar's
        ``parents.inputs.acc``); the record is empty and the run ids ``None``
        for an in-memory handoff. After an aggregation the table has no
        ``edge_id`` and may carry ``region_crossed``.
    """

    figure_name = "supply-use Sankey"

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_results(
        cls,
        results: Mapping[str, OptimResultsLike],
        acc: AccountingStructure,
        *,
        primary: Optional[str] = None,
        provenance: Optional[Provenance] = None,
    ) -> "PSUT":
        """Build a PSUT from ``{timestep: result}``, the solver's output shape.

        Each result's ``F_opt`` is placed on global edge ids through ``cols_t``, and
        every edge of that timestep, in every valuation, becomes one row carrying its
        block. An edge no block rule matches raises, and so does a
        non-finite ``F_opt`` or a procedural (mode B) accounting structure, which
        binds no roles.

        Parameters
        ----------
        results : mapping
            ``{timestep: result}``; each result exposes ``timestep``, ``F_opt`` and
            ``cols_t`` (:class:`OptimResultsLike`).
        acc : AccountingStructure
            The role-bound structure the results were solved on.
        primary : str, optional
            The valuation the views default to; the content valuation
            (``acc.valuation_roles.content``) when ``None``.
        provenance : Provenance, optional
            The lineage; an empty record when omitted.

        Returns
        -------
        PSUT
            The tidy table over every timestep and valuation.

        Raises
        ------
        ValueError
            If an edge matches no block, ``F_opt`` is not finite, or the structure
            binds no roles.
        """
        if acc.boundary_roles is None or acc.valuation_roles is None:
            raise ValueError(
                f"a PSUT needs a role-bound accounting structure; {acc.id!r} is "
                f"procedural (mode B) and binds no boundary or valuation roles"
            )
        if primary is None:
            primary = acc.valuation_roles.content
        if primary not in acc.valuation:
            raise ValueError(
                f"primary {primary!r} is not one of {acc.valuation} "
                f"(accounting structure {acc.id!r})"
            )
        if not results:
            raise ValueError("results is empty — nothing to materialise")

        meta  = acc.edge_meta
        block = classify_blocks(meta, acc.boundary_roles)
        if block.isna().any():
            raise ValueError(
                "edges outside the PSUT block taxonomy — (from_entity, from_role, "
                f"to_entity, to_role): {_unclassified_report(meta, block, acc.boundary_roles)}"
            )
        time = meta["time"].to_numpy()
        keep = ["edge_id", "valuation",
                "from_region", "from_sector", "from_entity",
                "to_region", "to_sector", "to_entity"]

        frames = []
        for t, res in results.items():
            t = str(t)
            if str(res.timestep) != t:
                raise ValueError(
                    f"results key {t!r} holds a result for timestep {res.timestep!r}"
                )
            positions = np.flatnonzero(time == t)
            frame = meta.iloc[positions][keep].copy()
            frame.insert(0, "period", t)
            frame.insert(2, "block", block.iloc[positions].to_numpy())
            frame["val"] = _period_values(res, positions)
            frames.append(frame[_TABLE_COLUMNS])

        table = (pd.concat(frames, ignore_index=True)
                   .sort_values(["period", "valuation", "block", "edge_id"],
                                ignore_index=True))
        nodes = acc.node_index.copy()
        if "entity_sub" not in nodes.columns:
            nodes["entity_sub"] = None
        nodes["role"] = boundary_role_values(acc.boundary_roles, nodes["sector"])
        nodes = nodes[_NODE_COLUMNS]

        counts = (table[table["valuation"] == primary]["block"]
                    .value_counts().sort_index().to_dict())
        logger.info(
            "PSUT %s: %d timestep(s) × %s, %d rows; per period in %s: %s",
            acc.id, len(frames), list(acc.valuation), len(table), primary,
            ", ".join(f"{b}={n // len(frames)}" for b, n in counts.items()),
        )
        roles = acc.valuation_roles
        units = {roles.gross: "kt", roles.content: f"kt {roles.content}"}
        return cls(table, nodes, valuations=list(acc.valuation), primary=primary,
                   valuation_units=units,
                   provenance=(provenance if provenance is not None
                               else Provenance(acc_id=acc.id)))

    @classmethod
    def from_opt_run(
        cls,
        opt_run_id: str,
        timesteps: Optional[Sequence] = None,
        *,
        data_dir:  str = "data",
        primary:   Optional[str] = None,
    ) -> "PSUT":
        """Build a PSUT from a persisted optimiser run of ``data_dir``.

        The tree of ``data_dir`` is :class:`pysuto.layout.DataLayout`.

        The accounting structure is found through provenance: the opt sidecar
        names its ``const_run_id``, whose sidecar names the ``acc`` id and version;
        the structure under ``<data_dir>/proc/acc`` is checked against that version,
        the two versions' edge universes read from the acc registry under
        ``<data_dir>/input``.

        Parameters
        ----------
        opt_run_id : str
            The opt run to load.
        timesteps : sequence, optional
            A subset of the run's timesteps; all of them when ``None``.
        data_dir : str, default ``"data"``
            The data directory.
        primary : str, optional
            The valuation the views default to; the content valuation when ``None``.

        Returns
        -------
        PSUT
            The tidy table of the run.
        """
        layout  = DataLayout(data_dir)
        opt_reg = OptimRunRegistry(layout.stage_dir("opt"))
        sidecar = opt_reg.load_sidecar(opt_run_id)
        const_run_id = (sidecar.get("parents", {})
                               .get("upstream", {})
                               .get("const_run_id"))
        if not const_run_id:
            raise KeyError(
                f"OptimRun {opt_run_id!r} sidecar has no parents.upstream.const_run_id"
            )
        const_reg     = ConstraintRunRegistry(layout.stage_dir("const"))
        const_sidecar = const_reg.load_sidecar(const_run_id)
        acc_ref = (const_sidecar.get("parents", {})
                                .get("inputs", {})
                                .get("acc", {}))
        acc_id  = acc_ref.get("id")
        if not acc_id:
            raise KeyError(
                f"ConstraintRun {const_run_id!r} sidecar has no parents.inputs.acc.id"
            )
        logger.info("Loading OptimRun %r → ConstraintRun %r → acc %r",
                    opt_run_id, const_run_id, acc_id)
        acc_dir = layout.stage_dir("acc")
        check_built_acc(acc_dir, acc_ref, InputRegistry("acc", root=layout.input),
                        EDGE_UNIVERSE_ROLE_KEYS)
        acc     = acc_store.load(acc_id, storage_dir=acc_dir)
        results = opt_reg.load(opt_run_id)
        if timesteps is not None:
            wanted  = [str(t) for t in timesteps]
            missing = [t for t in wanted if t not in results]
            if missing:
                raise KeyError(
                    f"timesteps {missing} are not in OptimRun {opt_run_id!r}: "
                    f"{list(results)}"
                )
            results = {t: results[t] for t in wanted}

        return cls.from_results(
            results, acc, primary=primary,
            provenance=Provenance(acc_id=acc.id, acc_ref=acc_ref,
                                  opt_run_id=opt_run_id, const_run_id=const_run_id),
        )

    # ------------------------------------------------------------------
    # Time selection — period is carried, never aggregated
    # ------------------------------------------------------------------

    def at(self, period) -> "PSUT":
        """Return the rows of one period as a new PSUT.

        Parameters
        ----------
        period : str
            A period label present in the table.

        Returns
        -------
        PSUT
            The view over that period.

        Raises
        ------
        KeyError
            If the period is not in the table.
        """
        period = str(period)
        if period not in self.periods():
            raise KeyError(f"period {period!r} not in PSUT: {self.periods()}")
        return self._derive(self.table[self.table["period"] == period])

    # ------------------------------------------------------------------
    # Aggregation — a pushforward on the table (issue #24)
    # ------------------------------------------------------------------

    def aggregate(self, region=None, sector=None, *,
                  keep_crossings: bool = False) -> "PSUT":
        """Aggregate regions and sectors as a pushforward on the tidy table.

        A concordance map ``{old_label: new_label}`` applies to **both** the ``from_``
        and the ``to_`` facet; a label absent from a map keeps its name, a key naming
        no existing label raises. A sector map may only merge sectors of one entity
        kind (and boundary category), so a sector still names one kind.

        Rows are then summed over every key column: ``period``, ``valuation``,
        ``block`` and the entity kinds stay in the key, so nothing merges across
        them and time is never aggregated. ``edge_id`` does not survive.

        ``keep_crossings=True`` stamps ``region_crossed`` — ``from_region !=
        to_region`` at the resolution *before* this relabel, OR-ed with any
        earlier stamp — into the key, so the realized traded share survives a
        region collapse (GLOSSARY "Traded (realized) vs tradable"). The call is
        appended to ``aggregation``.

        Parameters
        ----------
        region : dict or str, optional
            A region concordance map; one string collapses every region to that
            label (``'World'``).
        sector : dict, optional
            A sector concordance map.
        keep_crossings : bool, default ``False``
            Stamp ``region_crossed`` into the key before the relabel.

        Returns
        -------
        PSUT
            The aggregated view.

        Raises
        ------
        ValueError
            If no argument asks for an aggregation.
        """
        if region is None and sector is None and not keep_crossings:
            raise ValueError(
                "nothing to aggregate: give region=, sector= or keep_crossings=True"
            )
        tbl   = self.table.copy()
        nodes = self.nodes.copy()

        if keep_crossings:
            crossed = tbl["from_region"].to_numpy() != tbl["to_region"].to_numpy()
            if "region_crossed" in tbl.columns:
                crossed |= tbl["region_crossed"].to_numpy(dtype=bool)
            tbl["region_crossed"] = crossed

        region_map = self._coerce_map(region, "region", nodes["region"])
        sector_map = self._coerce_map(sector, "sector", nodes["sector"])
        for col in ("from_region", "to_region"):
            tbl[col] = tbl[col].map(lambda x: region_map.get(x, x))
        for col in ("from_sector", "to_sector"):
            tbl[col] = tbl[col].map(lambda x: sector_map.get(x, x))
        nodes["region"] = nodes["region"].map(lambda x: region_map.get(x, x))
        nodes["sector"] = nodes["sector"].map(lambda x: sector_map.get(x, x))
        nodes = nodes.drop_duplicates(ignore_index=True)

        kinds = nodes[["sector", "entity", "entity_sub", "role"]].drop_duplicates()
        clash = kinds[kinds.duplicated("sector", keep=False)].sort_values("sector")
        if not clash.empty:
            raise ValueError(
                "sector map merges different entity kinds — a sector must name one kind: "
                + "; ".join(f"{r.sector}: {r.entity}/{r.entity_sub}/{r.role}"
                            for r in clash.itertuples())
            )

        key = [c for c in tbl.columns if c not in ("edge_id", "val")]
        out = (tbl.groupby(key, sort=False, dropna=False)["val"].sum()
                  .reset_index()
                  .sort_values(key, ignore_index=True))
        step = {
            "region":         (region if (region is None or isinstance(region, str))
                               else dict(region)),
            "sector":         None if sector is None else dict(sector),
            "keep_crossings": bool(keep_crossings),
        }
        return self._derive(out, nodes, self.provenance.with_step(step))

    @staticmethod
    def _coerce_map(spec, dim: str, labels: pd.Series) -> dict:
        if spec is None:
            return {}
        present = set(labels.unique().tolist())
        if isinstance(spec, str):
            if dim != "region":
                raise TypeError(
                    "sector= must be a mapping {old: new}; a one-label collapse "
                    "would merge entity kinds"
                )
            return {lab: spec for lab in present}
        spec = dict(spec)
        unknown = sorted(set(spec) - present)
        if unknown:
            raise KeyError(f"{dim} map names labels that do not exist: {unknown}")
        return spec

    # ------------------------------------------------------------------
    # Block views — pivots of the table on the node universe
    # ------------------------------------------------------------------

    def block(self, name: str, period=None, valuation=None) -> pd.DataFrame:
        """Return one block of one (period, valuation) as a labelled matrix.

        Rows and columns are reindexed on the node universe.

        Parameters
        ----------
        name : str
            A block name: ``S``, ``U``, ``Y``, ``E``, ``O``, ``P`` or ``W``.
        period : str, optional
            A period label; the latest one when ``None``.
        valuation : str, optional
            A valuation; the primary one when ``None``.

        Returns
        -------
        pandas.DataFrame
            The block matrix.

        Raises
        ------
        KeyError
            If ``name`` is not a block.
        """
        if name not in BLOCK_AXES:
            raise KeyError(f"unknown block {name!r}; blocks are {BLOCKS}")
        period, valuation = self.resolve(period, valuation)
        rows, cols = (axis_labels(self.nodes, ax) for ax in BLOCK_AXES[name])
        tbl = self.table
        sub = tbl[(tbl["block"] == name) & (tbl["period"] == period)
                  & (tbl["valuation"] == valuation)]
        return pivot(sub, rows, cols)

    def S(self, period=None, valuation=None) -> pd.DataFrame:
        """Return the supply block of one (period, valuation).

        Parameters
        ----------
        period : str, optional
            A period label; the latest one when ``None``.
        valuation : str, optional
            A valuation; the primary one when ``None``.

        Returns
        -------
        pandas.DataFrame
            Rows ``(region, process)``, columns ``(region, flow)``.
        """
        return self.block("S", period, valuation)

    def U(self, period=None, valuation=None) -> pd.DataFrame:
        """Return the use block of one (period, valuation).

        Parameters
        ----------
        period : str, optional
            A period label; the latest one when ``None``.
        valuation : str, optional
            A valuation; the primary one when ``None``.

        Returns
        -------
        pandas.DataFrame
            Rows ``(region, flow)``, columns ``(region, process)``.
        """
        return self.block("U", period, valuation)

    def Y(self, period=None, valuation=None) -> pd.DataFrame:
        """Return the final-use block of one (period, valuation).

        Parameters
        ----------
        period : str, optional
            A period label; the latest one when ``None``.
        valuation : str, optional
            A valuation; the primary one when ``None``.

        Returns
        -------
        pandas.DataFrame
            Rows ``(region, flow)``, columns ``(region, final_demand)``.
        """
        return self.block("Y", period, valuation)

    def E(self, period=None, valuation=None) -> pd.DataFrame:
        """Return the nature-input block of one (period, valuation).

        Parameters
        ----------
        period : str, optional
            A period label; the latest one when ``None``.
        valuation : str, optional
            A valuation; the primary one when ``None``.

        Returns
        -------
        pandas.DataFrame
            Rows ``(region, nature)``, columns ``(region, process)``.
        """
        return self.block("E", period, valuation)

    def O(self, period=None, valuation=None) -> pd.DataFrame:
        """Return the secondary-input block of one (period, valuation).

        Parameters
        ----------
        period : str, optional
            A period label; the latest one when ``None``.
        valuation : str, optional
            A valuation; the primary one when ``None``.

        Returns
        -------
        pandas.DataFrame
            Rows ``(region, secondary)``, columns ``(region, process)``.
        """
        return self.block("O", period, valuation)

    def P(self, period=None, valuation=None) -> pd.DataFrame:
        """Return the residual-output block of one (period, valuation).

        Parameters
        ----------
        period : str, optional
            A period label; the latest one when ``None``.
        valuation : str, optional
            A valuation; the primary one when ``None``.

        Returns
        -------
        pandas.DataFrame
            Rows ``(region, process)``, columns ``(region, secondary)``.
        """
        return self.block("P", period, valuation)

    def W(self, period=None, valuation=None) -> pd.DataFrame:
        """Return the discard-to-nature block of one (period, valuation).

        Parameters
        ----------
        period : str, optional
            A period label; the latest one when ``None``.
        valuation : str, optional
            A valuation; the primary one when ``None``.

        Returns
        -------
        pandas.DataFrame
            Rows ``(region, process)``, columns ``(region, nature)``.
        """
        return self.block("W", period, valuation)

    # ------------------------------------------------------------------
    # Realized concentration — the ratio of two valuations, per edge
    # ------------------------------------------------------------------

    def realized_conc(self, period=None, *, numerator: Optional[str] = None,
                      denominator: Optional[str] = None) -> pd.DataFrame:
        """Return the per-edge ratio of two valuations.

        The ratio is the *ex-post* concentration of the materialised flows (GLOSSARY
        "Realized conc"), to be read against the parametric ``conc``. The ratio of
        two near-zero flows is noise (the solver's concentration rows are soft, and
        a tiny flow can carry a content above its mass at negligible cost): filter on
        ``val_<denominator>`` before reading grades.

        Parameters
        ----------
        period : str, optional
            A period label; every period when ``None``.
        numerator : str, optional
            The numerator valuation; the primary one when ``None``.
        denominator : str, optional
            The denominator valuation; the only other valuation when ``None``.

        Returns
        -------
        pandas.DataFrame
            One row per (period, edge template) with ``val_<numerator>``,
            ``val_<denominator>`` and ``conc`` (NaN where the denominator is zero).

        Raises
        ------
        ValueError
            If the denominator is ambiguous or equals the numerator.
        KeyError
            If a valuation or the period is not in the table.
        """
        num = self.primary if numerator is None else numerator
        if denominator is None:
            others = [v for v in self.valuations if v != num]
            if len(others) != 1:
                raise ValueError(
                    f"denominator= is required: the PSUT holds {self.valuations}"
                )
            den = others[0]
        else:
            den = denominator
        for v in (num, den):
            if v not in self.valuations:
                raise KeyError(f"valuation {v!r} not in PSUT: {self.valuations}")
        if num == den:
            raise ValueError("numerator and denominator are the same valuation")

        sub = self.table
        if period is not None:
            period = str(period)
            if period not in self.periods():
                raise KeyError(f"period {period!r} not in PSUT: {self.periods()}")
            sub = sub[sub["period"] == period]
        key = [c for c in sub.columns if c not in ("valuation", "edge_id", "val")]
        a = sub[sub["valuation"] == num].set_index(key)["val"].rename(f"val_{num}")
        b = sub[sub["valuation"] == den].set_index(key)["val"].rename(f"val_{den}")
        out = pd.concat([a, b], axis=1).reset_index()
        n = out[f"val_{num}"].to_numpy(dtype=float)
        d = out[f"val_{den}"].to_numpy(dtype=float)
        nz = d != 0
        out["conc"] = np.where(nz, n / np.where(nz, d, 1.0), np.nan)
        return out

    # ------------------------------------------------------------------
    # The input-output side (ADR 0037): a derived view, never persisted
    # ------------------------------------------------------------------

    def to_piot(self, construct: str = "market_share", level: str = "Z"):
        """Return the input-output side of this table as a PIOT.

        The market-share (industry-by-industry) construct is built at level ``'Z'``
        (the process network, with ``Z()``, ``D()`` and the process-network
        ``sankey()``) or on to ``'A'`` and ``'L'``; ``'suh_product'`` raises
        ``NotImplementedError``. A PIOT is a derived view and is never persisted.

        Parameters
        ----------
        construct : str, default ``"market_share"``
            The construct: ``'market_share'``.
        level : str, default ``"Z"``
            The last level to build: ``'Z'``, ``'A'`` or ``'L'``.

        Returns
        -------
        PIOT
            The :class:`~pysuto.piot.PIOT` built from this table.
        """
        from .piot import PIOT                              # lazy: piot imports psut
        return PIOT.from_psut(self, construct=construct, level=level)
