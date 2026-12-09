"""conc.py
=======
``ConcordanceTable`` (the src -> root edge mapping, built by ``from_raw``) and
``WeightMatrix`` (the sparse W[src_edge, root_edge] assembled from it); Stage 1's
two persisted objects. ``from_raw`` is three steps: maps, user weights, fan policy.
"""

from __future__ import annotations

import os
import pickle
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from pysuto.acc import node_ids_of
from pysuto.unc import PedigreeScores, UncertaintyMixin


# =============================================================================
# CONCORDANCE TABLE
# =============================================================================

class ConcordanceTable:
    """
    Hold the raw src→root edge mapping table that :meth:`from_raw` builds.

    The object owns ``tab`` (a DataFrame with ``src_*``, ``root_*``, ``weight_value``
    and ``weight_mode`` columns), ``src_edges`` (the deduplicated src-edge index) and
    ``src_edge_to_id`` (its lookup). Weights of one src edge are normalized to sum to 1.

    Parameters
    ----------
    tab : pandas.DataFrame
        The mapping rows; ``weight_mode`` is ``"user"`` or ``"uniform"``. The object
        keeps a copy.
    acc_struct : AccountingStructure
        Accounting structure whose root edges the rows name.
    id : str, default "ct_test"
        Identifier of the table.
    odir : str, default "data/proc/conc"
        Output directory.

    Raises
    ------
    ValueError
        If a ``"user"`` row has no ``weight_value``, or the weights of a src edge do
        not sum to 1.
    """

    SRC_COLS = [
        "src_sector_from", "src_entity_from", "src_region_from",
        "src_sector_to",   "src_entity_to",   "src_region_to",
        "src_time",        "src_valuation",
    ]

    def __init__(self,
                 tab: pd.DataFrame,
                 acc_struct,
                 id: str = "ct_test",
                 odir: str = "data/proc/conc"):

        self.id         = id
        self.odir       = odir
        self.acc_struct = acc_struct
        self.acc_used   = acc_struct.id

        self.tab = tab.copy()

        # ``from_raw`` is the only constructor call: its edge join already guarantees
        # that every row names a node and a root edge of ``acc_struct``.
        self._impute_weights()
        self._validate_weight_sums()
        self._build_src_index()

    # ------------------------------------------------------------------ #
    # Weight imputation                                                    #
    # ------------------------------------------------------------------ #

    def _impute_weights(self):
        # Validate user weights are populated
        mask_user = self.tab["weight_mode"] == "user"
        if mask_user.any() and self.tab.loc[mask_user, "weight_value"].isnull().any():
            raise ValueError("weight_mode='user' rows must have weight_value set")

        # Uniform rows contribute equally (weight 1.0) before normalization.
        # Normalizing the whole group by its sum handles three cases uniformly:
        #   B  all-uniform  : all get 1/N
        #   A  all-user     : user values divided by their total
        #   C  mixed        : user values + 1.0 per uniform row, then normalized
        self.tab.loc[self.tab["weight_mode"] == "uniform", "weight_value"] = 1.0
        grp_sum = self.tab.groupby(self.SRC_COLS)["weight_value"].transform("sum")
        self.tab["weight_value"] = self.tab["weight_value"] / grp_sum

    def _validate_weight_sums(self):
        sums = self.tab.groupby(self.SRC_COLS)["weight_value"].sum()
        if not np.allclose(sums.values, 1.0):
            raise ValueError(f"Weights do not sum to 1:\n{sums}")

    # ------------------------------------------------------------------ #
    # Src-edge index                                                       #
    # ------------------------------------------------------------------ #

    def _build_src_index(self):
        self.src_edges = (
            self.tab[self.SRC_COLS]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        # to_numpy is ~10× faster than iterrows for building the lookup dict
        arr = self.src_edges[self.SRC_COLS].to_numpy()
        self.src_edge_to_id = {tuple(row): i for i, row in enumerate(arr)}
        self.n_src_edges  = len(self.src_edges)
        self.n_root_edges = len(self.acc_struct.edge_index)

    @property
    def unit(self) -> str:
        """
        Mass unit of the feed's values, for logs and axis labels.

        Returns
        -------
        str
            ``"kt"`` (gross mass), or ``"kt <content>"`` when every root edge sits on
            the content valuation of the accounting structure.
        """
        roles = getattr(self.acc_struct, "valuation_roles", None)
        on = set(self.tab["root_valuation"].unique())
        if roles is not None and on == {roles.content}:
            return f"kt {roles.content}"
        return "kt"

    def zero_weight_domestic_legs(self, exclude_sectors_to) -> pd.DataFrame:
        """
        Find the domestic legs that a weighted fan gives exactly 0, with their src edge.

        Inside a fan whose weights sum to 1, a domestic leg (region_from ==
        region_to) at user weight 0 is a statement: the weights give the region
        none of its own supply. Legs into ``exclude_sectors_to`` are skipped.

        Parameters
        ----------
        exclude_sectors_to : iterable of str
            Root sectors whose incoming legs are skipped.

        Returns
        -------
        pandas.DataFrame
            int64 columns ``src_id`` (row of ``src_edges``) and ``edge_id`` (root
            edge), one row per such leg.
        """
        t = self.tab
        is_zero_domestic = ((t["weight_mode"] == "user") & (t["weight_value"] == 0.0)
                            & (t["root_region_from"] == t["root_region_to"])
                            & ~t["root_sector_to"].isin(list(exclude_sectors_to)))
        rows = t.loc[is_zero_domestic]
        src = [self.src_edge_to_id[k]
               for k in rows[self.SRC_COLS].itertuples(index=False, name=None)]
        return pd.DataFrame({"src_id":  np.asarray(src, dtype=np.int64),
                             "edge_id": rows["edge_id"].to_numpy(dtype=np.int64)})

    # ------------------------------------------------------------------ #
    # from_raw factory                                                     #
    # ------------------------------------------------------------------ #
    @classmethod
    def from_raw(cls,
                raw_df: pd.DataFrame,
                acc_struct,
                sector_map_df: pd.DataFrame,
                region_map_df: pd.DataFrame,
                time_map_df: pd.DataFrame,
                valuation_map_df: pd.DataFrame,
                var_map_df: pd.DataFrame,
                aux_col: Optional[str] = None,
                aux_sides: Optional[dict] = None,
                allow_unmatched_edges: bool = True,
                id: str = "ct_from_raw",
                user_weights_df: Optional[pd.DataFrame] = None,
                leg_filter: Optional[dict] = None,
                drop_unweighted_fans: bool = False):
        """Build the concordance of ``raw_df`` onto the root edges of ``acc_struct``.

        Parameters
        ----------
        raw_df : DataFrame
            The feed's raw rows; its index is kept as ``raw_id`` in the table.
        acc_struct : AccountingStructure
            Supplies the root nodes and edges the rows are joined onto.
        sector_map_df, region_map_df, time_map_df, valuation_map_df : DataFrame
            The ``src_* -> root_*`` maps of the feed's concordance workbook.
        var_map_df : DataFrame
            ``raw_var -> src_var``: which raw column fills which src column, per
            ``aux_col`` value where the map has that column.
        aux_col, aux_sides : str, dict, optional
            The raw column that tells supply rows from use rows and its vocabulary:
            each value maps to ``"from"`` or ``"to"``, the endpoint its rows classify.
        allow_unmatched_edges : bool
            Collect raw rows that match no edge (with a warning) instead of raising.
        id : str
            The concordance's id.
        user_weights_df : DataFrame, optional
            Route-and-year weights for single-endpoint fans (ADR 0002 option D);
            columns ``root_sector_from, root_sector_to, root_region_from,
            root_region_to, root_time, weight``, unique per key.
        leg_filter : dict, optional
            ``{src_sector_to: required root_sector_from}``, the fan policy of ADR 0008.
        drop_unweighted_fans : bool
            Do not distribute fans that have no weights (ADR 0008).

        Returns
        -------
        ConcordanceTable
            With ``unmatched_raw_rows`` and ``undistributed_raw_rows`` attached.

        Raises
        ------
        ValueError
            If the relation is structurally impossible, a primary side is unmapped, an
            ``aux_col`` value is unknown, ``aux_col`` is set without ``aux_sides``, a fan
            is left without legs, rows are unmatched while ``allow_unmatched_edges`` is
            False, or user weights have no value.
        """
        tab, unmatched = _match_edges(
            raw_df, acc_struct, sector_map_df, region_map_df, time_map_df,
            valuation_map_df, var_map_df, aux_col, aux_sides, allow_unmatched_edges)
        tab = _apply_user_weights(tab, user_weights_df)
        tab, undistributed = apply_fan_policy(tab, leg_filter, drop_unweighted_fans)

        instance = cls(tab=tab, acc_struct=acc_struct, id=id)
        instance.unmatched_raw_rows = unmatched
        instance.undistributed_raw_rows = undistributed
        return instance


# =============================================================================
# FROM_RAW STEPS
# =============================================================================

def _root_edge_table(acc_struct) -> pd.DataFrame:
    """The root edges of ``acc_struct`` with sector, entity and region of both ends.

    Columns: those of ``edge_index`` plus ``from_`` and ``to_`` ``sector``, ``entity``,
    ``region``; ``time`` is a string (the maps and the raw data use string year
    labels)."""
    # Each accounting node has sector/entity/region; edges are joined with node
    # attributes
    node_rows = [
        {"node_id": nid, "sector": t[0], "entity": t[1], "region": t[2]}
        for t, nid in acc_struct.node_to_id.items()
    ]
    node_df = pd.DataFrame(node_rows)

    from_nodes = node_df.rename(columns={
        "node_id": "from_id", "sector": "from_sector",
        "entity": "from_entity", "region": "from_region"
    })
    to_nodes = node_df.rename(columns={
        "node_id": "to_id", "sector": "to_sector",
        "entity": "to_entity", "region": "to_region"
    })

    edges = (
        acc_struct.edge_index
        .merge(from_nodes, on="from_id", how="left")
        .merge(to_nodes, on="to_id", how="left")
    )
    # Normalise time to str — acc_struct stores int64 but all mapping
    # tables and raw data use string year labels ("1995", "1996", …).
    # Must happen before any merge on the "time" / "root_time" key.
    edges["time"] = edges["time"].astype(str)
    return edges


def _match_edges(raw_df, acc_struct, sector_map_df, region_map_df, time_map_df,
                 valuation_map_df, var_map_df, aux_col, aux_sides, allow_unmatched_edges):
    """Maps step of ``ConcordanceTable.from_raw``: raw rows onto root edges.

    Returns the concordance table with uniform weights and ``raw_id`` (a DataFrame) and
    the sorted raw indices that match no edge. Raises as ``from_raw`` documents for the
    mapping, the structural check and ``allow_unmatched_edges``."""
    # --------------------------------------------------
    # 0) Copy raw data & preserve original index
    # --------------------------------------------------
    # This keeps a pointer to the original row for diagnostics
    df = raw_df.copy().reset_index(drop=False).rename(columns={"index": "_raw_idx"})

    # --------------------------------------------------
    # 1) Initialize SRC columns
    # --------------------------------------------------
    # Guarantee these exist for raw→src mapping
    src_cols = [
        "src_sector_from", "src_entity_from", "src_region_from",
        "src_sector_to",   "src_entity_to",   "src_region_to",
        "src_time", "src_valuation"
    ]
    for c in src_cols:
        df[c] = pd.Series([pd.NA] * len(df), dtype="object")

    # --------------------------------------------------
    # 2) RAW → SRC mapping (vectorized, aux-aware)
    # --------------------------------------------------
    # Map each raw variable to the corresponding src column, conditional on the
    # auxiliary category
    for _, r in var_map_df.iterrows():
        raw_var = r["raw_var"]
        src_var = r["src_var"]
        aux_val = r[aux_col] if (aux_col and aux_col in r.index) else None

        if aux_val is not None and not pd.isna(aux_val):
            mask = df[aux_col] == aux_val
        else:
            mask = pd.Series(True, index=df.index)

        df.loc[mask, src_var] = df.loc[mask, raw_var].astype("object")

    edges = _root_edge_table(acc_struct)
    # --------------------------------------------------
    # 4) Prepare mapping tables (multi-mapping safe)
    # --------------------------------------------------
    def prep_map(df_map, src_col, root_col):
        return df_map[[src_col, root_col]].drop_duplicates()

    sec_map = prep_map(sector_map_df, "src_sector", "root_sector")
    reg_map = prep_map(region_map_df, "src_region", "root_region")
    t_map   = prep_map(time_map_df, "src_time", "root_time")
    t_map["root_time"] = t_map["root_time"].astype(str)
    v_map   = prep_map(valuation_map_df, "src_valuation", "root_valuation")

    # --------------------------------------------------
    # 5) Process Supply / Use separately
    # --------------------------------------------------
    merged_parts = []
    work_parts = []

    def process_side(df_part, side):
        df_work = df_part.copy()

        # --------------------------------------------------
        # Map BOTH sides (from and to) to root classifications
        # so the edge join can be constrained on both endpoints.
        # --------------------------------------------------

        # from-side
        df_work = df_work.merge(
            sec_map.rename(columns={"src_sector": "src_sector_from",
                                    "root_sector": "root_sector_from"}),
            on="src_sector_from", how="left"
        )
        df_work = df_work.merge(
            reg_map.rename(columns={"src_region": "src_region_from",
                                    "root_region": "root_region_from"}),
            on="src_region_from", how="left"
        )

        # to-side (skip merge when column is entirely absent/NaN — dtype guard)
        if df_work["src_sector_to"].notna().any():
            df_work = df_work.merge(
                sec_map.rename(columns={"src_sector": "src_sector_to",
                                        "root_sector": "root_sector_to"}),
                on="src_sector_to", how="left"
            )
        else:
            df_work["root_sector_to"] = np.nan
        if df_work["src_region_to"].notna().any():
            df_work = df_work.merge(
                reg_map.rename(columns={"src_region": "src_region_to",
                                        "root_region": "root_region_to"}),
                on="src_region_to", how="left"
            )
        else:
            df_work["root_region_to"] = np.nan

        # time & valuation
        df_work = df_work.merge(t_map, on="src_time",      how="left")
        df_work = df_work.merge(v_map, on="src_valuation", how="left")

        # Which root columns are the authoritative join keys for this side,
        # and which are constraints from the opposite side?
        if side == "from":
            # Primary key: from-side (what was explicitly classified in raw data)
            # Constraint:  to-side may be NA if not provided — skip if so
            edge_keys = ["from_sector", "from_region", "time", "valuation"]
            df_keys   = ["root_sector_from", "root_region_from",
                         "root_time", "root_valuation"]
            primary_root_cols   = ["root_sector_from", "root_region_from"]
            primary_edge_cols   = ["from_sector",      "from_region"]
            secondary_root_cols = ["root_sector_to",   "root_region_to"]
            secondary_edge_cols = ["to_sector",        "to_region"]
        else:
            edge_keys = ["to_sector", "to_region", "time", "valuation"]
            df_keys   = ["root_sector_to", "root_region_to",
                         "root_time", "root_valuation"]
            primary_root_cols   = ["root_sector_to",   "root_region_to"]
            primary_edge_cols   = ["to_sector",        "to_region"]
            secondary_root_cols = ["root_sector_from", "root_region_from"]
            secondary_edge_cols = ["from_sector",      "from_region"]

        # Fail fast if primary-side root mapping is missing
        if df_work[df_keys].isna().any().any():
            raise ValueError(
                f"Missing src→root mapping on primary side ({side}) rows")

        # --------------------------------------------------
        # 5b) PRE-FILTER on primary side (joint sector+region pair)
        # --------------------------------------------------
        valid_pairs = (
            edges[[primary_edge_cols[0], primary_edge_cols[1]]]
            .drop_duplicates()
            .rename(columns={
                primary_edge_cols[0]: primary_root_cols[0],
                primary_edge_cols[1]: primary_root_cols[1],
            })
        )
        feasible_mask = (
            df_work[primary_root_cols]
            .merge(valid_pairs, on=primary_root_cols, how="left", indicator=True)
            ["_merge"].eq("both").values
        )
        df_work_filtered = df_work[feasible_mask]

        # --------------------------------------------------
        # 6) Merge with edges on primary-side keys
        # --------------------------------------------------
        merged = edges.merge(
            df_work_filtered,
            left_on=edge_keys,
            right_on=df_keys,
            how="inner",
            suffixes=("_edge", "")
        )

        # --------------------------------------------------
        # 6b) Filter on secondary-side root classification
        # --------------------------------------------------
        # The raw data may classify the opposite endpoint (e.g. Type=Ore in a Use
        # row).
        # After the edge join we must drop any matched edge whose opposite-side
        # attributes don't agree with the root classification derived from that
        # raw column — otherwise edges are accepted purely because the primary
        # endpoint matched, regardless of what the other endpoint actually is.
        for src_col, edge_col in zip(secondary_root_cols, secondary_edge_cols):
            has_constraint = merged[src_col].notna()
            mismatch       = merged[src_col] != merged[edge_col]
            merged = merged[~(has_constraint & mismatch)]

        return merged, df_work_filtered

    # aux_sides is the case's vocabulary of aux_col: each value maps to the
    # endpoint its rows classify, "from" (a supply row) or "to" (a use row).
    if aux_col:
        if aux_sides is None:
            raise ValueError(f"aux_col={aux_col!r} needs aux_sides: the {aux_col} "
                             f"values mapped to 'from' (supply) or 'to' (use)")
        bad = sorted(set(aux_sides.values()) - {"from", "to"})
        if bad:
            raise ValueError(f"aux_sides maps to {bad}; a side is 'from' or 'to'")
        for val in df[aux_col].dropna().unique():
            if val not in aux_sides:
                raise ValueError(f"Unknown {aux_col}: {val}")
            m, w = process_side(df[df[aux_col] == val], aux_sides[val])

            merged_parts.append(m)
            work_parts.append(w)
    else:
        m, w = process_side(df, "from")
        merged_parts.append(m)
        work_parts.append(w)

    merged      = pd.concat(merged_parts, ignore_index=True)
    df_work_all = pd.concat(work_parts,   ignore_index=False)

    # --------------------------------------------------
    # 7) Match-quality validation
    # --------------------------------------------------
    # (a) Structural validity — when a raw row classifies BOTH endpoints, the
    #     resulting (from_sector → to_sector) relation must EXIST in the
    #     accounting structure. A classified relation with no corresponding
    #     edge (e.g. Mining→Concentrate, when concentrate is produced by MF)
    #     is a hard topology error and is always fatal.
    #
    #     Rows that classify only one endpoint may legitimately fan out across
    #     that node's edges (the split is resolved by weights — e.g. BACI
    #     trade distributed over consuming sectors), so they are NOT checked
    #     here.
    valid_sector_pairs = set(zip(edges["from_sector"], edges["to_sector"]))
    both_classified = (
        df_work_all["root_sector_from"].notna()
        & df_work_all["root_sector_to"].notna()
    )
    if both_classified.any():
        impossible = sorted(
            set(zip(
                df_work_all.loc[both_classified, "root_sector_from"],
                df_work_all.loc[both_classified, "root_sector_to"],
            ))
            - valid_sector_pairs
        )
        if impossible:
            shown = impossible[:10]
            more = f" (+{len(impossible) - 10} more)" if len(impossible) > 10 else ""
            raise ValueError(
                "Structurally impossible relation(s): no edge exists in the "
                f"accounting structure for sector pair(s) {shown}{more}. Both "
                "the 'from' and 'to' node of a classified relation must form a "
                "real edge (e.g. Mining→Concentrate does not exist — "
                "concentrate is produced by MF)."
            )

    # (b) Unmatched (coverage) — a raw row whose _raw_idx never appears in the
    #     merged result, regardless of whether it was dropped by the
    #     pre-filter or the inner join.
    unmatched = sorted(set(df["_raw_idx"]) - set(merged["_raw_idx"]))

    if unmatched:
        msg = (
            f"{len(unmatched)} raw rows are not associated with any edge. "
            f"Examples: {unmatched[:5]}"
        )
        if allow_unmatched_edges:
            warnings.warn(msg)
        else:
            raise ValueError(msg)

    # --------------------------------------------------
    # 8) Populate all remaining fields from edges
    # --------------------------------------------------
    # root_* always come from the matched edge attributes
    merged["root_sector_from"] = merged["from_sector"]
    merged["root_region_from"] = merged["from_region"]
    merged["root_entity_from"] = merged["from_entity"]
    merged["root_sector_to"]   = merged["to_sector"]
    merged["root_region_to"]   = merged["to_region"]
    merged["root_entity_to"]   = merged["to_entity"]

    # src_* fall back to "<any>" for whichever endpoint the raw data did not
    # classify (e.g. Supply rows don't classify the to-side; Use rows don't
    # classify the from-side). "<any>" keeps a single src edge that fans
    # across the node's matching edges via normalised weights (mass-
    # preserving). The classified (primary) side is always non-null, so this
    # fallback is a no-op there. NOTE: this must be symmetric — filling the
    # unclassified side with the concrete matched-edge attribute instead
    # materialises one src edge per matched region and replicates the raw
    # value across them (the ICSG single-endpoint fan-out inflation bug).
    merged["src_sector_from"] = merged["src_sector_from"].fillna("<any>")
    merged["src_region_from"] = merged["src_region_from"].fillna("<any>")
    merged["src_sector_to"]   = merged["src_sector_to"].fillna("<any>")
    merged["src_region_to"]   = merged["src_region_to"].fillna("<any>")

    # Entity follows the sector: for a *classified* endpoint, sector → entity
    # is 1:1, so the concrete edge entity is correct and deterministic. For an
    # *unclassified* ("<any>") endpoint the sector is open and spans entities
    # (e.g. a real Flow producer AND the SB system-boundary/import source), so
    # the entity must also be "<any>" — otherwise it re-splits the single src
    # edge per entity and replicates the value (see ADR 0002).
    merged["src_entity_from"] = np.where(
        merged["src_sector_from"] == "<any>", "<any>", merged["root_entity_from"])
    merged["src_entity_to"]   = np.where(
        merged["src_sector_to"] == "<any>", "<any>", merged["root_entity_to"])

    # --------------------------------------------------
    # 9) Build final WeightMatrix table
    # --------------------------------------------------
    tab = pd.DataFrame({
        "src_sector_from": merged["src_sector_from"],
        "src_entity_from": merged["src_entity_from"],
        "src_region_from": merged["src_region_from"],
        "src_sector_to":   merged["src_sector_to"],
        "src_entity_to":   merged["src_entity_to"],
        "src_region_to":   merged["src_region_to"],
        "src_time":        merged["src_time"],
        "src_valuation":   merged["src_valuation"],

        "root_sector_from": merged["root_sector_from"],
        "root_entity_from": merged["root_entity_from"],
        "root_region_from": merged["root_region_from"],
        "root_sector_to":   merged["root_sector_to"],
        "root_entity_to":   merged["root_entity_to"],
        "root_region_to":   merged["root_region_to"],
        "root_time":        merged["root_time"],
        "root_valuation":   merged["root_valuation"],

        "weight_value": np.nan,
        "weight_mode": "uniform",
        # include edge id
        "edge_id": merged["edge_id"],
        "raw_id" : merged["_raw_idx"]
    }).reset_index(drop=True)

    return tab, unmatched


def _apply_user_weights(tab, user_weights_df):
    """Weights step of ``from_raw``: the rows that match a user route-and-year key.

    Returns ``tab`` with ``weight_mode='user'`` and the supplied weight on those rows;
    ``user_weights_df`` of None or empty leaves ``tab`` as it is. Raises if its key is
    not unique."""
    # user_weights_df columns: root_sector_from, root_sector_to,
    # root_region_from, root_region_to, root_time, weight.
    # Rows matching that full bilateral-route + year key get weight_mode='user'
    # and the supplied raw weight; _impute_weights() then normalises all
    # weights per src_edge group, treating any remaining uniform rows as
    # weight=1 before normalising. The region+time keys let a caller reweight
    # a single-endpoint producer fan per bilateral route X→Y and per year —
    # e.g. BACI-trade-share weighting of the ICSG fan (ADR 0002 option D).
    # The key (sectors, regions, time) must be unique in user_weights_df so
    # the left-merge preserves tab rows 1:1 (``validate`` raises otherwise).
    if user_weights_df is not None and not user_weights_df.empty:
        uw = (user_weights_df[["root_sector_from", "root_sector_to",
                               "root_region_from", "root_region_to",
                               "root_time", "weight"]]
              .rename(columns={"weight": "_uw"})
              .copy())
        # root_time may be int on one side and str on the other; align on str.
        uw["root_time"] = uw["root_time"].astype(str)
        tab["_rt_str"]  = tab["root_time"].astype(str)
        uw = uw.rename(columns={"root_time": "_rt_str"})
        tab = tab.merge(
            uw,
            on=["root_sector_from", "root_sector_to",
                "root_region_from", "root_region_to", "_rt_str"],
            how="left", validate="many_to_one",
        )
        mask = tab["_uw"].notna()
        tab.loc[mask, "weight_value"] = tab.loc[mask, "_uw"]
        tab.loc[mask, "weight_mode"]  = "user"
        tab.drop(columns=["_uw", "_rt_str"], inplace=True)
    return tab


def apply_fan_policy(tab, leg_filter=None, drop_unweighted_fans=False):
    """Fan-policy step of ``from_raw`` (ADR 0008) on a concordance table.

    Parameters
    ----------
    tab : DataFrame
        The concordance rows (``from_raw``'s columns, ``weight_mode`` set).
    leg_filter : dict, optional
        ``{src_sector_to: required root_sector_from}``; other legs of such a fan go.
    drop_unweighted_fans : bool
        Do not distribute fans that have no weights.

    Returns
    -------
    (DataFrame, list)
        The kept rows with a fresh index and the sorted raw ids of the fans not
        distributed.

    Raises
    ------
    ValueError
        If a fan keeps no leg under ``leg_filter``.
    """
    src_cols = ConcordanceTable.SRC_COLS
    # leg_filter and drop_unweighted_fans are the fan policy of ADR 0008.
    # leg_filter: {src_sector_to → required root_sector_from}. A src
    # variable that names its input product (e.g. Smelting_Scrap) must
    # only land on legs of that supplier sector — the '<any>' open side
    # otherwise fans onto every incoming edge of the consumer node, and
    # route-keyed user weights from *other* products bleed onto the
    # wrong legs. A fan left with zero legs means the mapping targets a
    # structurally nonexistent edge family → hard error.
    if leg_filter:
        required = tab["src_sector_to"].map(leg_filter)
        is_q     = required.notna()
        keep     = ~is_q | (tab["root_sector_from"] == required)
        grp_keep = keep.groupby([tab[c] for c in src_cols]).transform("any")
        dead     = is_q & ~grp_keep
        if dead.any():
            ex = (tab.loc[dead, ["src_sector_to", "src_region_to", "src_time"]]
                  .drop_duplicates())
            raise ValueError(
                f"leg_filter: {len(ex)} fan(s) have no root leg with the "
                f"required supplier sector — the src→root mapping targets a "
                f"structurally nonexistent edge family. Examples:\n"
                f"{ex.head(5).to_string(index=False)}"
            )
        n_legs_dropped = int((~keep).sum())
        if n_legs_dropped:
            warnings.warn(
                f"leg_filter: dropped {n_legs_dropped} cross-sector fan "
                f"leg(s) whose root_sector_from does not match the src "
                f"variable's input product."
            )
        tab = tab.loc[keep].reset_index(drop=True)

    # drop_unweighted_fans: no weight → no distribution. Fans (N>1) with
    # user weights drop their remaining uniform legs; all-uniform fans are
    # not distributed at all (their raw rows leave the table and are
    # excluded from the mass-conservation total). N==1 exact matches keep
    # the single uniform leg.
    undistributed: list = []
    if drop_unweighted_fans:
        grp      = tab.groupby(src_cols)["weight_mode"]
        has_wgt  = grp.transform(lambda s: s.ne("uniform").any())
        n_legs   = grp.transform("size")
        is_unif  = tab["weight_mode"] == "uniform"
        # a weighted fan whose weights sum to 0 cannot be distributed
        # either (normalization would yield NaN — previously the uniform
        # leg absorbed the whole value)
        wsum     = (tab["weight_value"].where(~is_unif, 0.0)
                    .groupby([tab[c] for c in src_cols]).transform("sum"))
        drop_leg = is_unif & has_wgt & (n_legs > 1) & (wsum > 0)
        drop_fan = (n_legs > 1) & (~has_wgt | (wsum == 0))
        undistributed = sorted(
            tab.loc[drop_fan, "raw_id"].dropna().unique().tolist())
        if drop_leg.any() or drop_fan.any():
            n_fans = tab.loc[drop_fan, src_cols].drop_duplicates().shape[0]
            warnings.warn(
                f"drop_unweighted_fans: {n_fans} unweighted fan(s) not "
                f"distributed ({len(undistributed)} raw rows), plus "
                f"{int(drop_leg.sum())} unweighted leg(s) dropped from "
                f"weighted fans."
            )
        tab = tab.loc[~(drop_leg | drop_fan)].reset_index(drop=True)
    return tab, undistributed


# =============================================================================
# WEIGHT MATRIX
# =============================================================================

class WeightMatrix(UncertaintyMixin):
    """
    Sparse matrix W[src_edge, root_edge] built from a ``ConcordanceTable``.

    The constructor takes a fully built concordance and does not rebuild it.

    Parameters
    ----------
    concordance : ConcordanceTable
        Source of the weights; the matrix inherits its accounting structure.
    id : str, optional
        Identifier; defaults to the id of the concordance.
    odir : str, default "data/proc/conc"
        Output directory.

    Raises
    ------
    ValueError
        If a concordance row names no root edge.
    """

    def __init__(self,
                 concordance: ConcordanceTable,
                 id: Optional[str] = None,
                 odir: str = "data/proc/conc"):

        # Inherit acc_struct from the concordance table
        self.id         = id or concordance.id
        self.odir       = odir
        self.acc_struct = concordance.acc_struct
        self.acc_used   = concordance.acc_struct.id

        # Optional slots — populated lazily
        self.pedigree:       Optional[PedigreeScores] = None
        self.F_src:          Optional[np.ndarray]     = None
        self.weight_matrix:  Optional[sp.csr_matrix]  = None

        self.concordance  = concordance

        self._build_weight_matrix()

    # ------------------------------------------------------------------ #
    # Root-edge lookup (internal helper)                                  #
    # ------------------------------------------------------------------ #

    # _get_root_edge_id removed — superseded by vectorised merge in _build_weight_matrix

    # ------------------------------------------------------------------ #
    # Matrix construction                                                  #
    # ------------------------------------------------------------------ #

    def _build_weight_matrix(self):
        ct = self.concordance

        # ── Step 1: map each concordance row's root nodes → from_id / to_id ──
        tab = ct.tab.copy()
        tab["_from_id"] = node_ids_of(self.acc_struct, tab, "from")
        tab["_to_id"]   = node_ids_of(self.acc_struct, tab, "to")

        # ── Step 2: resolve root edge_id via a single vectorised merge ──────
        edge_lookup = self.acc_struct.edge_index[
            ["from_id","to_id","time","valuation","edge_id"]
        ].copy()
        edge_lookup["time"] = edge_lookup["time"].astype(str)

        tab = tab.merge(
            edge_lookup.rename(columns={
                "from_id": "_from_id", "to_id": "_to_id",
                "time": "root_time", "valuation": "root_valuation",
                "edge_id": "_root_edge_id",
            }),
            on=["_from_id", "_to_id", "root_time", "root_valuation"],
            how="left",
        )

        if tab["_root_edge_id"].isna().any():
            n_bad = tab["_root_edge_id"].isna().sum()
            raise ValueError(
                f"Could not resolve root edge_id for {n_bad} concordance rows")

        # ── Step 3: resolve src_id: the row of ``ct.src_edges`` holding its src key ──
        src_pos = pd.MultiIndex.from_frame(ct.src_edges[ct.SRC_COLS]).get_indexer(
            pd.MultiIndex.from_frame(tab[ct.SRC_COLS]))
        if (src_pos < 0).any():
            raise KeyError(tuple(tab.loc[src_pos < 0, ct.SRC_COLS].iloc[0]))
        tab["_src_id"] = src_pos

        # ── Step 4: build COO sparse matrix ─────────────────────────────────
        src_ids  = tab["_src_id"].to_numpy(dtype=np.int64)
        root_ids = tab["_root_edge_id"].to_numpy(dtype=np.int64)
        weights  = tab["weight_value"].to_numpy(dtype=float)

        self.weight_matrix = sp.coo_matrix(
            (weights, (src_ids, root_ids)),
            shape=(ct.n_src_edges, ct.n_root_edges),
        ).tocsr()

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def save(self, **kwargs):
        """Pickle the weight matrix with its concordance.

        Parameters
        ----------
        **kwargs
            ``path``: the file to write; it defaults to ``<odir>/<id>.pkl``.
        """
        path = kwargs.get("path", os.path.join(self.odir, f"{self.id}.pkl"))
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)   # not odir: a path wins
        with open(path, "wb") as f:
            pickle.dump({
                "id":            self.id,
                "acc_id":        self.acc_used,
                "weight_matrix": self.weight_matrix,
                # Embed the concordance so a round-trip load is self-contained
                "concordance_tab":        self.concordance.tab,
                "concordance_src_edges":  self.concordance.src_edges,
                "concordance_id":         self.concordance.id,
            }, f)

    @classmethod
    def load(cls, id: str, acc_struct, **kwargs) -> "WeightMatrix":
        """Read a weight matrix saved by :meth:`save`.

        Parameters
        ----------
        id : str
            The id of the weight matrix.
        acc_struct : pysuto.acc.AccountingStructure
            The accounting structure that the matrix was built against.
        **kwargs
            ``odir``: the directory, ``data/proc/conc`` by default; ``path``: the file,
            ``<odir>/<id>.pkl`` by default.

        Returns
        -------
        pysuto.conc.WeightMatrix
            The weight matrix, with its concordance restored.
        """
        odir = kwargs.get("odir", "data/proc/conc")
        path = kwargs.get("path", os.path.join(odir, f"{id}.pkl"))
        with open(path, "rb") as f:
            data = pickle.load(f)

        # Reconstruct concordance shell (no re-validation needed)
        ct = ConcordanceTable.__new__(ConcordanceTable)
        ct.id            = data["concordance_id"]
        ct.odir          = odir
        ct.acc_struct    = acc_struct
        ct.acc_used      = data["acc_id"]
        ct.tab           = data["concordance_tab"]
        ct.src_edges     = data["concordance_src_edges"]
        ct.src_edge_to_id = {
            tuple(row): i for i, row in data["concordance_src_edges"].iterrows()
        }
        ct.n_src_edges  = len(ct.src_edges)
        ct.n_root_edges = len(acc_struct.edge_index)

        obj = cls.__new__(cls)
        obj.id            = data["id"]
        obj.odir          = odir
        obj.acc_struct    = acc_struct
        obj.acc_used      = data["acc_id"]
        obj.concordance   = ct
        obj.weight_matrix = data["weight_matrix"]
        return obj
