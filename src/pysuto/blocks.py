"""
blocks.py
=========
Stage 6 — the block taxonomy of a tidy edge table and the one pivot that turns
rows into a labelled matrix (ADR 0037, ADR 0034).

An :class:`Axis` names one side of a block: the entity kind of its nodes, the
boundary role of an ``SB`` node, and the name of the level it labels. A block
is its row axis and its column axis, and :data:`BLOCK_AXES` holds all seven —
the single table from which :func:`classify_blocks` reads the endpoint rules
and :func:`axis_labels` reads the labels. The level names are the framework's
role words (GLOSSARY "Role"); the labels are the case's sectors.

Blocks (PIOLab / ADR 0007)::

    S  Process         → Flow                 supply (useful output)
    U  Flow            → Process              use
    Y  Flow            → SB·final_demand      final use
    E  SB·nature       → Process              nature input
    O  SB·secondary    → Process              secondary input
    P  Process         → SB·secondary         residual output
    W  Process         → SB·nature            discard to nature (empty without a discard)

:func:`pivot` is the one sum-pivot-and-reindex: PSUT blocks, the PIOT's ``Z``,
``D`` and ``y`` call it with a pair of label indexes, so every matrix is
labelled from the node universe, whatever rows it holds.
"""
from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

import pandas as pd

from .acc import BoundaryRole, boundary_role_values


class Axis(NamedTuple):
    """One side of a block: the nodes ``(entity, role)`` select, labelled at ``name``.

    Parameters
    ----------
    entity : str
        The entity kind of the nodes (``Process``, ``Flow`` or ``SB``).
    role : str or None
        A boundary role value (ADR 0034); ``None`` selects any role.
    name : str
        The name of the level the axis labels.
    """
    entity: str
    role:   Optional[str]
    name:   str


PROCESS      = Axis("Process", None,                              "process")
FLOW         = Axis("Flow",    None,                              "flow")
NATURE       = Axis("SB",      BoundaryRole.NATURE.value,         "nature")
SECONDARY    = Axis("SB",      BoundaryRole.SECONDARY.value,      "secondary")
FINAL_DEMAND = Axis("SB",      BoundaryRole.FINAL_DEMAND.value,   "final_demand")

# block ← (row axis, column axis); an edge belongs to the block whose row axis
# holds its source and whose column axis holds its target.
#: The seven blocks, each as ``(row axis, column axis)``: an :class:`Axis` pair.
BLOCK_AXES = {
    "S": (PROCESS,   FLOW),
    "U": (FLOW,      PROCESS),
    "Y": (FLOW,      FINAL_DEMAND),
    "E": (NATURE,    PROCESS),
    "O": (SECONDARY, PROCESS),
    "P": (PROCESS,   SECONDARY),
    "W": (PROCESS,   NATURE),
}
BLOCKS = tuple(BLOCK_AXES)


def classify_blocks(edge_meta: pd.DataFrame, roles: dict) -> pd.Series:
    """Return the block label of each row of ``edge_meta``.

    Parameters
    ----------
    edge_meta : pandas.DataFrame
        One row per edge, with ``from_entity``, ``to_entity``, ``from_sector`` and
        ``to_sector``.
    roles : dict
        Maps an SB sector label to its boundary role (``acc.boundary_roles``).

    Returns
    -------
    pandas.Series
        The block label per row, indexed like ``edge_meta``; ``None`` for an edge
        no block matches.
    """
    fe = edge_meta["from_entity"].to_numpy()
    te = edge_meta["to_entity"].to_numpy()
    fr = boundary_role_values(roles, edge_meta["from_sector"])
    tr = boundary_role_values(roles, edge_meta["to_sector"])
    block = pd.Series([None] * len(edge_meta), index=edge_meta.index, dtype=object)
    for label, (src, dst) in BLOCK_AXES.items():
        m = (fe == src.entity) & (te == dst.entity)
        if src.role is not None:
            m &= (fr == src.role)
        if dst.role is not None:
            m &= (tr == dst.role)
        block[m] = label
    return block


def axis_labels(nodes: pd.DataFrame, axis: Axis) -> pd.MultiIndex:
    """Return the sorted ``(region, sector)`` labels of the nodes ``axis`` selects.

    Parameters
    ----------
    nodes : pandas.DataFrame
        The node universe, with ``entity``, ``role``, ``region`` and ``sector``.
    axis : Axis
        The side of a block.

    Returns
    -------
    pandas.MultiIndex
        The labels; the levels are named ``region`` and ``axis.name``.
    """
    n = nodes[nodes["entity"] == axis.entity]
    if axis.role is not None:
        n = n[n["role"] == axis.role]
    n = n.sort_values(["region", "sector"])
    return pd.MultiIndex.from_arrays(
        [n["region"].to_numpy(), n["sector"].to_numpy()], names=["region", axis.name]
    )


def pivot(
    rows: pd.DataFrame,
    row_labels: pd.MultiIndex,
    col_labels: pd.MultiIndex,
    *,
    index:   Sequence[str] = ("from_region", "from_sector"),
    columns: Sequence[str] = ("to_region", "to_sector"),
    values:  str = "val",
) -> pd.DataFrame:
    """Sum ``rows`` into a float64 matrix reindexed onto the two label indexes.

    Keys of ``index`` and ``columns`` outside the labels are dropped, cells without a
    row are 0.0 and the level names are the labels'. No rows give the zero matrix.

    Parameters
    ----------
    rows : pandas.DataFrame
        The tidy rows to sum.
    row_labels, col_labels : pandas.MultiIndex
        The labels of the result's rows and columns.
    index : sequence of str, default ``("from_region", "from_sector")``
        The ``rows`` columns that key the result's rows.
    columns : sequence of str, default ``("to_region", "to_sector")``
        The ``rows`` columns that key the result's columns.
    values : str, default ``"val"``
        The ``rows`` column that holds the values.

    Returns
    -------
    pandas.DataFrame
        The matrix of shape ``len(row_labels)`` × ``len(col_labels)``.
    """
    if rows.empty:
        return pd.DataFrame(0.0, index=row_labels, columns=col_labels)
    m = rows.pivot_table(index=list(index), columns=list(columns),
                         values=values, aggfunc="sum", fill_value=0.0)
    m = m.reindex(index=row_labels, columns=col_labels, fill_value=0.0)
    m.index.names   = row_labels.names
    m.columns.names = col_labels.names
    return m.astype(float)
