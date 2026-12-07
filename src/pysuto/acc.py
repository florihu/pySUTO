"""
acc.py
======
AccountingStructure — defines the admissible node/edge space for a
physical accounting system, plus per-edge lower/upper bounds used by
the linear optimiser.

Acc spec
--------
An accounting structure is declared by one dict, the **acc spec** (ADR 0046)::

    {"sectors":    [{"name": "Make",   "entity": "Process"},
                    {"name": "Scrap",  "entity": "SB", "sub": "S1",        # sub optional
                     "role": "secondary"}, ...],                          # SB only
     "regions":    ["R1", ...],                     # nodes = sectors × regions
     "valuations": [{"name": "Mass", "role": "gross"},
                    {"name": "Metal","role": "content"}],
     "times":      ["1995", ...],                   # every label a str
     "supply":     {"Make": ["F1", "F2"], ...},    # adjacency lists
     "use":        {"F1": ["P2", "P3"], ...},
     "tradable":   ["F1", ...],
     "accounting": [{"from": "Flow", "to": "Process", "same_region": False}, ...],
     "bounds":     [...],    # optional: records with the bounds file's column names
     "masks":      [...],    # optional: records with the masks.csv column names
     "absent":     [{"sector": "Mine", "region": "R2"}, ...]}   # optional: nodes left out

A region lacks a sector when the spec lists the pair under ``absent``: the node is not
built, and no edge starts or ends at it.

``AccountingStructure.from_spec`` builds from it. Two readers produce it:
``read_acc_spec_json`` from one ``acc.json``, ``read_acc_spec_ods`` from the four files
described below, which ``AccountingStructure(root_file_path=..., rules_file_path=...)``
reads the same way; ``read_acc_spec_dir`` picks the reader from what a directory holds.

Roles
-----
The labels are the case's; the **roles** are the framework's (ADR 0034, GLOSSARY "Role").
Every ``SB`` sector binds its label to a :class:`BoundaryRole` (``nature``, ``secondary``,
``final_demand``) and every valuation to a :class:`ValuationRole` (``content``,
``gross``). The library reads roles through :attr:`AccountingStructure.boundary_roles` (SB sector
→ boundary role) and :attr:`AccountingStructure.valuation_roles` (``.content``, ``.gross``),
never the labels. The entity kinds ``Process | Flow | SB`` are reserved framework words,
not roles; a ``secondary`` node is an input on a use edge and a residual output on a
supply edge, so edge direction tells Scrap from Slag. Build and load raise unless
sector → entity is 1:1, every SB sector and no other carries a known boundary role, and
there is exactly one ``content`` and one ``gross`` valuation.

Root loading
------------
The root classification is read from an ODS/Excel file with four sheets:

    Sector_Entity : columns  Sector_name, Entity_name, role (the SB rows)
    Region        : column   Region_name
    Valuation     : columns  Valuation_name, role
    Time          : column   Time_name

Rule loading
------------
Admissibility rules are read from an ODS/Excel file with four sheets:

    Supply     : rows = from-Process/SB sectors, cols = to-Flow/SB sectors
                 A cell value of 1 means the (from→to) sector pair is a
                 valid *supply* edge (Process→Flow/SB).

    Use        : rows = from-Flow/SB sectors, cols = to-Process sectors
                 A cell value of 1 means the (from→to) sector pair is a
                 valid *use* edge (Flow/SB→Process).

    Trade      : columns Flow, Traded
                 A row with Traded==1 flags that flow as internationally
                 tradable.  Non-listed or NaN flows are non-tradable.

    Accounting : columns Entity_from, Entity_to, Same_reg
                 Same_reg==1  → the edge is only admissible between nodes
                                in the SAME region.
                 Same_reg==NaN→ cross-region edges are also admissible.

Combined admissibility logic
----------------------------
An edge (ni → nj, time t, valuation v) is admissible iff:

1. The (sector_from, sector_to) pair appears in Supply OR Use with value 1.
2. The entity-pair (entity_from, entity_to) is listed in Accounting.
3. If the Accounting row for that entity-pair has Same_reg == 1:
       region_from == region_to   (same-region only)
   Else if the edge is in the Use direction AND the from-sector is a
   tradable flow:
       any region pair is admissible
   Else (Supply direction or non-tradable Use):
       region_from == region_to

In plain English:
  • Supply edges (Process→Flow/SB) are ALWAYS same-region.
  • Use edges where the flow is tradable CAN be cross-region.
  • Use edges where the flow is non-tradable are same-region.
  • SB→Process edges follow the Accounting Same_reg flag.

Bounds design
-------------
Default bounds:  l_i = 0,  u_i = 1e9  (all flows are non-negative)

Exceptions are stored in an ODS/Excel file (sheet "Sheet1" or "bounds").
A rule matches by (sector_from, sector_to, valuation); region and time
are optional filters.  Unspecified filter columns (*) match everything.

Excel/ODS format  columns:
    Sector_from / sector_from : str
    Sector_to   / sector_to   : str
    Valuation   / valuation   : str
    Region_from / region_from : str   (optional)
    Region_to   / region_to   : str   (optional)
    Time        / time        : str   (optional)
    Lower / lower             : float
    Upper / upper             : float

Named masks
-----------
After ``__init__`` returns, ``self.masks`` is a ``dict[str, np.ndarray]`` of
boolean masks of shape ``(n_edges,)``. Built-in entries: ``supply``, ``use``,
``tradable``, ``sb``, ``cross_region`` (region_from != region_to; the edge scope of
bilateral feeds, ADR 0014). User-defined masks can be added via an optional
``masks.csv`` co-located with ``root.ods`` (see :mod:`pysuto.masks`), via
``apply_mask_overlay(path)``, or programmatically via
``register_mask(name, array_or_callable)``.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .admissibility import edge_index_from_pairs, node_pair_table, structural_masks
from .input_registry import ACC_ODS_FILES, ACC_SPEC, InputRegistry

from .logging import get_logger
from .masks import MaskRuleSet, coerce_mask, match_selector, read_masks_csv


# =============================================================================
# Roles  — the framework's meta-model; a case binds its labels to them (ADR 0034)
# =============================================================================

class BoundaryRole(str, Enum):
    """The framework role of an ``SB`` sector (GLOSSARY "Role").

    A string enum: ``NATURE`` (``"nature"``), ``SECONDARY`` (``"secondary"``) and
    ``FINAL_DEMAND`` (``"final_demand"``).

    Parameters
    ----------
    *values
        The role's string value; the call returns the member of that value.
    """
    NATURE       = "nature"
    SECONDARY    = "secondary"
    FINAL_DEMAND = "final_demand"


class ValuationRole(str, Enum):
    """The framework role of a valuation: contained content or gross mass.

    A string enum: ``CONTENT`` (``"content"``) and ``GROSS`` (``"gross"``).

    Parameters
    ----------
    *values
        The role's string value; the call returns the member of that value.
    """
    CONTENT = "content"
    GROSS   = "gross"


#: The entity kinds whose nodes carry a balance; ``SB`` nodes are open endpoints.
BALANCE_ENTITIES = frozenset({"Flow", "Process"})


@dataclass(frozen=True)
class ValuationRoles:
    """The valuation labels a case binds to the two valuation roles."""
    content: str
    gross:   str


def boundary_role_values(roles: dict, sectors) -> np.ndarray:
    """The boundary role of each sector label as its value string (``"nature"``,
    ``"secondary"``, ``"final_demand"``), ``None`` where the sector carries none.

    Compare the result with ``BoundaryRole.X.value``: numpy does not compare an object
    array elementwise with a ``str``-Enum scalar.
    """
    by_value = {s: BoundaryRole(r).value for s, r in roles.items()}
    return np.array([by_value.get(s) for s in np.asarray(sectors, dtype=object)],
                    dtype=object)


def node_ids_of(acc_struct, frame: pd.DataFrame, end: str,
                prefix: str = "root_") -> np.ndarray:
    """Node ids of the rows of ``frame``, read from one end of its edges.

    The ``(sector, entity, region)`` of each row sit in the columns
    ``{prefix}sector_{end}``, ``{prefix}entity_{end}`` and ``{prefix}region_{end}``
    (``end`` is ``"from"`` or ``"to"``); the lookup is ``acc_struct.node_to_id``,
    vectorised and in row order.

    Raises
    ------
    KeyError
        If a row is not a node of ``acc_struct`` (the first one is named).
    """
    node_to_id = acc_struct.node_to_id
    nodes = pd.MultiIndex.from_tuples(list(node_to_id))
    ids   = np.fromiter(node_to_id.values(), dtype=np.int64, count=len(node_to_id))
    cols  = [frame[f"{prefix}{part}_{end}"] for part in ("sector", "entity", "region")]
    pos   = nodes.get_indexer(pd.MultiIndex.from_arrays(cols))
    if (pos < 0).any():
        bad = int(np.flatnonzero(pos < 0)[0])
        raise KeyError(tuple(np.asarray(c)[bad] for c in cols))
    return ids[pos]


def _bind_roles(sectors: list, valuations: list) -> tuple:
    """Validate the role bindings and return ``(roles, valuations)``.

    Parameters
    ----------
    sectors : list of dict
        Records with ``name``, ``entity`` and, on an ``SB`` sector, ``role``.
    valuations : list of dict
        Records with ``name`` and ``role``.

    Returns
    -------
    tuple
        ``{SB sector label: BoundaryRole}`` and a ``ValuationRoles`` value.

    Raises
    ------
    ValueError
        If a sector is declared twice (sector → entity is 1:1), an ``SB`` sector has no
        boundary role, a ``Process`` or ``Flow`` sector has a role, a role name is
        unknown, a valuation has no role, or the valuations are not exactly one
        ``content`` and one ``gross``.
    """
    entities: dict = {}
    for s in sectors:
        entities.setdefault(s["name"], []).append(s["entity"])
    twice = {name: ents for name, ents in entities.items() if len(ents) > 1}
    if twice:
        raise ValueError(f"acc spec: sector → entity must be 1:1; declared more than "
                         f"once: {twice}")

    roles: dict = {}
    for s in sectors:
        role = s.get("role")
        if s["entity"] != "SB":
            if role is not None:
                raise ValueError(f"acc spec: sector {s['name']!r} is a {s['entity']} "
                                 f"sector; only an SB sector carries a role, got {role!r}")
            continue
        if role is None:
            raise ValueError(f"acc spec: SB sector {s['name']!r} has no boundary role; "
                             f"expected one of {[r.value for r in BoundaryRole]}")
        try:
            roles[s["name"]] = BoundaryRole(role)
        except ValueError:
            raise ValueError(f"acc spec: SB sector {s['name']!r} has unknown boundary "
                             f"role {role!r}; expected one of "
                             f"{[r.value for r in BoundaryRole]}") from None

    by_role: dict = {r: [] for r in ValuationRole}
    for v in valuations:
        role = v.get("role")
        try:
            by_role[ValuationRole(role)].append(v["name"])
        except ValueError:
            what = "no role" if role is None else f"unknown role {role!r}"
            raise ValueError(f"acc spec: valuation {v['name']!r} has {what}; expected "
                             f"one of {[r.value for r in ValuationRole]}") from None
    wrong = {r.value: names for r, names in by_role.items() if len(names) != 1}
    if wrong:
        raise ValueError(f"acc spec: exactly one content and one gross valuation are "
                         f"required; got {wrong}")
    return roles, ValuationRoles(content=by_role[ValuationRole.CONTENT][0],
                             gross=by_role[ValuationRole.GROSS][0])


# =============================================================================
# Zero-dependency ODS reader  (stdlib only: zipfile + xml.etree)
# =============================================================================

def _read_ods(path: str, sheet_name=None) -> pd.DataFrame:
    """
    Read one sheet from an ODS file using only Python stdlib.
    No odfpy / openpyxl required.

    Parameters
    ----------
    path       : path to the .ods file
    sheet_name : sheet name string, or None for the first sheet

    Returns
    -------
    pd.DataFrame with string/None values (header row becomes column names).
    Numeric strings are left as str; callers cast with pd.to_numeric where needed.
    """
    _NS = {
        'table' : 'urn:oasis:names:tc:opendocument:xmlns:table:1.0',
        'text'  : 'urn:oasis:names:tc:opendocument:xmlns:text:1.0',
        'office': 'urn:oasis:names:tc:opendocument:xmlns:office:1.0',
    }
    _T = 'urn:oasis:names:tc:opendocument:xmlns:table:1.0'

    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read('content.xml'))

    spreadsheet = root.find('.//office:spreadsheet', _NS)
    tables      = spreadsheet.findall('table:table', _NS)
    sheet_map   = {t.attrib.get(f'{{{_T}}}name'): t for t in tables}

    if sheet_name is None:
        table = tables[0]
    elif sheet_name in sheet_map:
        table = sheet_map[sheet_name]
    else:
        raise KeyError(
            f"Sheet '{sheet_name}' not found in '{path}'. "
            f"Available: {list(sheet_map.keys())}"
        )

    rows_out = []
    for row_el in table.findall('table:table-row', _NS):
        cells = []
        for cell in row_el.findall('table:table-cell', _NS):
            repeat  = int(cell.attrib.get(f'{{{_T}}}number-columns-repeated', 1))
            val_el  = cell.find('text:p', _NS)
            val     = val_el.text if val_el is not None else None
            cells.extend([val] * repeat)
        # strip trailing empty cells
        while cells and cells[-1] is None:
            cells.pop()
        if any(c is not None for c in cells):
            rows_out.append(cells)

    if not rows_out:
        return pd.DataFrame()

    maxlen   = max(len(r) for r in rows_out)
    rows_out = [r + [None] * (maxlen - len(r)) for r in rows_out]
    df       = pd.DataFrame(rows_out[1:], columns=rows_out[0])
    return df


def _ods_sheet_names(path: str) -> list:
    """Return the list of sheet names in an ODS file (stdlib only)."""
    _T = 'urn:oasis:names:tc:opendocument:xmlns:table:1.0'
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read('content.xml'))
    ss     = root.find('.//{urn:oasis:names:tc:opendocument:xmlns:office:1.0}spreadsheet')
    tables = ss.findall(f'{{{_T}}}table')
    return [t.attrib.get(f'{{{_T}}}name') for t in tables]


def _read_bounds_file(path: str) -> list:
    """Read a bounds spreadsheet (ODS or XLSX) as records, one dict per rule."""
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.xlsx', '.xls'):
        xl = pd.ExcelFile(path)
        sheet = "bounds" if "bounds" in xl.sheet_names else xl.sheet_names[0]
        df = xl.parse(sheet)
        for col in ("lower", "upper"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    else:
        sheets = _ods_sheet_names(path)
        sheet = "bounds" if "bounds" in sheets else sheets[0]
        df = _read_ods(path, sheet)
    return df.to_dict("records")


DEFAULT_UPPER_BOUND: float = 1e9   # practical large value (not +inf) as default upper
DEFAULT_STORAGE_DIR: str   = r"data/proc/acc"


# =============================================================================
# Acc spec  — one declaration; ODS/CSV and JSON are its two formats (ADR 0046)
# =============================================================================

_SPEC_REQUIRED: tuple = ("sectors", "regions", "valuations", "times",
                         "supply", "use", "tradable", "accounting")
_SPEC_OPTIONAL: tuple = ("bounds", "masks", "absent")

# The keys of one entry. A sector's "role" is optional here; _bind_roles requires it on
# an SB sector and refuses it elsewhere (#119).
_SECTOR_KEYS:     tuple = ("name", "entity", "sub", "role")
_SECTOR_OPTIONAL: tuple = ("sub", "role")
_VALUATION_KEYS:  tuple = ("name", "role")
_ACCOUNTING_KEYS: tuple = ("from", "to", "same_region")
_ABSENT_KEYS:     tuple = ("sector", "region")


def _read_root_ods(path: str) -> dict:
    """The root ODS file as the spec's sectors, regions, valuations and times.

    Sheets: Sector_Entity (Sector_name, Entity_name, optional Entity_name_1 → ``sub``,
    ``role`` on the SB rows), Region (Region_name), Valuation (Valuation_name, ``role``),
    Time (Time_name). An empty ``role`` cell declares no role.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Root file not found: '{path}'")
    se  = _read_ods(path, "Sector_Entity")
    reg = _read_ods(path, "Region")
    val = _read_ods(path, "Valuation")
    tim = _read_ods(path, "Time")

    sectors = []
    for _, row in se.iterrows():
        sector = {"name":   str(row["Sector_name"]).strip(),
                  "entity": str(row["Entity_name"]).strip()}
        if "Entity_name_1" in se.columns and pd.notna(row["Entity_name_1"]):
            sector["sub"] = str(row["Entity_name_1"]).strip()
        if "role" in se.columns and pd.notna(row["role"]):
            sector["role"] = str(row["role"]).strip()
        sectors.append(sector)

    valuations = []
    for _, row in val.iterrows():
        valuation = {"name": str(row["Valuation_name"])}
        if "role" in val.columns and pd.notna(row["role"]):
            valuation["role"] = str(row["role"]).strip()
        valuations.append(valuation)

    return {
        "sectors":    sectors,
        "regions":    [str(r).strip() for r in reg["Region_name"]],
        "valuations": valuations,
        "times":      [str(t) for t in tim["Time_name"]],
    }


def _read_matrix(path: str, sheet: str) -> dict:
    """A 0/1 rules sheet as adjacency lists: row sector → column sectors marked "1"."""
    df = _read_ods(path, sheet)
    row_col = df.columns[0]              # first column = from-sector
    adjacency: dict = {}
    for _, row in df.iterrows():
        sector_from = str(row[row_col]).strip()
        for col in df.columns[1:]:
            if pd.notna(row[col]) and str(row[col]).strip() == "1":
                adjacency.setdefault(sector_from, []).append(str(col).strip())
    return adjacency


def _read_rules_ods(path: str) -> dict:
    """The rules ODS file as the spec's supply, use, tradable and accounting entries.

    Sheets: Supply and Use (0/1 matrices, first column = from-sector), Trade (Flow,
    Traded), Accounting (Entity_from, Entity_to, Same_reg).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Rules file not found: '{path}'")

    def _is_one(value) -> bool:
        return bool(pd.notna(value) and str(value).strip() == "1")

    trade = _read_ods(path, "Trade")
    trade.columns = [c.strip().lower() for c in trade.columns]
    tradable = [str(row["flow"]).strip() for _, row in trade.iterrows()
                if _is_one(row.get("traded"))]

    acc = _read_ods(path, "Accounting")
    acc.columns = [c.strip() for c in acc.columns]
    accounting = [
        {"from":        str(row["Entity_from"]).strip(),
         "to":          str(row["Entity_to"]).strip(),
         "same_region": _is_one(row.get("Same_reg"))}
        for _, row in acc.iterrows()
    ]
    return {
        "supply":     _read_matrix(path, "Supply"),
        "use":        _read_matrix(path, "Use"),
        "tradable":   tradable,
        "accounting": accounting,
    }


def read_acc_spec_ods(root_path:   str,
                      rules_path:  str,
                      bounds_path: Optional[str] = None,
                      masks_path:  Optional[str] = None) -> dict:
    """Read an acc spec from the ODS/CSV files of a case.

    Parameters
    ----------
    root_path, rules_path : str
        ``root.ods`` and ``rules.ods`` (sheets in the module docstring).
    bounds_path : str, optional
        ``bounds.ods`` (or ``.xlsx``); its rows become the spec's ``bounds`` records.
    masks_path : str, optional
        ``masks.csv``; its rows become the spec's ``masks`` records.

    Returns
    -------
    dict
        The acc spec; ``bounds`` / ``masks`` only when their file is given.
    """
    spec = {**_read_root_ods(root_path), **_read_rules_ods(rules_path)}
    if bounds_path is not None:
        spec["bounds"] = _read_bounds_file(bounds_path)
    if masks_path is not None:
        spec["masks"] = read_masks_csv(masks_path)
    return spec


def read_acc_spec_json(path: str) -> dict:
    """Read an acc spec from one ``acc.json``: the document is the spec dict itself.

    Parameters
    ----------
    path : str
        Path of the JSON file.

    Returns
    -------
    dict
        The acc spec (keys in the module docstring).
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_acc_spec_dir(path) -> dict:
    """Read the acc spec one directory declares.

    The directory is an input registry's ``current/`` or ``vN/``. The spec comes from
    ``acc.json`` when it holds one, else from ``root.ods`` + ``rules.ods`` with
    ``bounds.ods`` and ``masks.csv`` where present.

    Parameters
    ----------
    path : str or path-like
        The directory.

    Returns
    -------
    dict
        The acc spec (keys in the module docstring).

    Raises
    ------
    ValueError
        If *path* holds ``acc.json`` and a file of the ODS/CSV format: one of the two
        would be ignored (ADR 0046).
    """
    path = Path(path)
    if (path / ACC_SPEC).is_file():
        ods_beside_json = [n for n in ACC_ODS_FILES if (path / n).is_file()]
        if ods_beside_json:
            raise ValueError(
                f"{path} holds {ACC_SPEC} and {ods_beside_json}: an acc spec is "
                f"read from {ACC_SPEC} or from root.ods + rules.ods, never both "
                f"(ADR 0046)"
            )
        return read_acc_spec_json(str(path / ACC_SPEC))
    optional = {name: str(path / name) if (path / name).is_file() else None
                for name in ("bounds.ods", "masks.csv")}
    return read_acc_spec_ods(str(path / "root.ods"), str(path / "rules.ods"),
                             optional["bounds.ods"], optional["masks.csv"])


def _check_keys(entry, keys: tuple, optional: tuple, where: str) -> None:
    """``KeyError`` naming a missing key of *entry*; ``ValueError`` on an unknown key."""
    if not isinstance(entry, dict):
        raise TypeError(f"acc spec: {where} must be a dict; got {entry!r}")
    for key in keys:
        if key not in optional and key not in entry:
            raise KeyError(f"acc spec: {where} is missing required key {key!r}")
    unknown = sorted(set(entry) - set(keys), key=str)
    if unknown:
        raise ValueError(f"acc spec: {where} has unknown key(s) {unknown}; "
                         f"expected {list(keys)}")


def _validate_spec(spec: dict) -> None:
    """Raise on a missing or unknown key, a value of the wrong type, an empty sector,
    region, valuation or time axis, a duplicated region, valuation or time, or a rule
    naming a sector or entity the spec does not declare. Nothing is coerced; the roles
    are validated when the root is set (``_bind_roles``)."""
    _check_keys(spec, _SPEC_REQUIRED + _SPEC_OPTIONAL, _SPEC_OPTIONAL, "the top level")
    for i, sector in enumerate(spec["sectors"]):
        _check_keys(sector, _SECTOR_KEYS, _SECTOR_OPTIONAL, f"sectors[{i}]")
    for i, valuation in enumerate(spec["valuations"]):
        _check_keys(valuation, _VALUATION_KEYS, (), f"valuations[{i}]")
    for i, rule in enumerate(spec["accounting"]):
        _check_keys(rule, _ACCOUNTING_KEYS, (), f"accounting[{i}]")
        if not isinstance(rule["same_region"], bool):
            raise TypeError(f"acc spec: accounting[{i}] same_region must be a bool; "
                            f"got {rule['same_region']!r}")
    for i, record in enumerate(spec.get("absent") or []):
        _check_keys(record, _ABSENT_KEYS, (), f"absent[{i}]")

    labels = ([s[k] for s in spec["sectors"] for k in _SECTOR_KEYS if k in s]
              + list(spec["regions"]) + [v["name"] for v in spec["valuations"]]
              + list(spec["times"]))
    not_str = [x for x in labels if not isinstance(x, str)]
    if not_str:
        raise TypeError(f"acc spec labels must be strings; got {not_str[:5]!r}")

    for key, names in (("sectors", [s["name"] for s in spec["sectors"]]),
                       ("regions", spec["regions"]),
                       ("valuations", [v["name"] for v in spec["valuations"]]),
                       ("times", spec["times"])):
        if not names:
            raise ValueError(f"acc spec: {key} is empty")
        # a sector declared twice is _bind_roles's 1:1 check
        duplicated = sorted({n for n in names if names.count(n) > 1})
        if duplicated and key != "sectors":
            raise ValueError(f"acc spec: {key} declares {duplicated} more than once")

    sectors = {s["name"] for s in spec["sectors"]}
    absent  = [(r["sector"], r["region"]) for r in spec.get("absent") or []]
    for sector, region in absent:
        if sector not in sectors or region not in spec["regions"]:
            what = f"sector {sector!r}" if sector not in sectors else f"region {region!r}"
            raise ValueError(f"acc spec: absent names {what}, which the spec does not "
                             f"declare")
    repeated = sorted({pair for pair in absent if absent.count(pair) > 1})
    if repeated:
        raise ValueError(f"acc spec: absent lists {repeated} more than once")
    named = {key: set(spec[key]) | {t for tos in spec[key].values() for t in tos}
             for key in ("supply", "use")}
    named["tradable"] = set(spec["tradable"])
    for key, names in named.items():
        undeclared = sorted(names - sectors, key=str)
        if undeclared:
            raise ValueError(f"acc spec: {key} names sector(s) {undeclared}, which no "
                             f"sectors entry declares")

    entities = {s["entity"] for s in spec["sectors"]}
    for rule in spec["accounting"]:
        for end in ("from", "to"):
            if rule[end] not in entities:
                raise ValueError(
                    f"acc spec: accounting pair {rule['from']!r} → {rule['to']!r} names "
                    f"entity {rule[end]!r}, which no sector declares; "
                    f"declared: {sorted(entities)}"
                )


def _rule_tables(spec: dict) -> tuple:
    """The spec's rule entries as the four tables :meth:`RuleSet.from_tables` takes."""
    supply_pairs = {(f, t) for f, tos in spec["supply"].items() for t in tos}
    use_pairs    = {(f, t) for f, tos in spec["use"].items()    for t in tos}
    accounting   = {(r["from"], r["to"]): r["same_region"] for r in spec["accounting"]}
    return supply_pairs, use_pairs, set(spec["tradable"]), accounting


# =============================================================================
# Acc compatibility  — two versions compared on the keys a consumer reads (#119)
# =============================================================================

#: The keys that define the edge universe — what Stage 2 checks against its feed runs
#: (a feed reads no role).
EDGE_UNIVERSE_KEYS: tuple = _SPEC_REQUIRED + ("absent",)
#: The edge universe and the roles — what Stages 4 (warm start) and 6 check against the
#: built acc (the PSUT blocks are read by role).
EDGE_UNIVERSE_ROLE_KEYS: tuple = EDGE_UNIVERSE_KEYS + ("role",)
#: Every key — what Stages 2 and 3 check against the built acc (Stage 2 clips to the
#: bounds and reads the recipes by role; bounds and masks enter G).
ALL_SPEC_KEYS: tuple = _SPEC_REQUIRED + _SPEC_OPTIONAL + ("role",)

# The copper case's labels, bound for one legacy path only: a version that declares no
# roles (acc/copper v4 and older) is compared through them (#119).
_LEGACY_BOUNDARY_ROLES  = {"Nature": "nature", "SEM": "secondary", "FD": "final_demand"}
_LEGACY_VALUATION_ROLES = {"Mass": "gross", "CC": "content"}


def _declared_roles(spec: dict) -> list:
    """``(kind, label, role)`` of every SB sector and valuation of a spec, sorted. A
    label with no role takes the legacy binding; any other raises, a role is never
    guessed."""
    out = []
    for s in spec["sectors"]:
        if s["entity"] == "SB":
            role = s.get("role") or _LEGACY_BOUNDARY_ROLES.get(s.get("sub"))
            if role is None:
                raise ValueError(f"SB sector {s['name']!r} declares no role and "
                                 f"{s.get('sub')!r} is not a copper boundary label")
            out.append(("sector", s["name"], role))
    for v in spec["valuations"]:
        role = v.get("role") or _LEGACY_VALUATION_ROLES.get(v["name"])
        if role is None:
            raise ValueError(f"valuation {v['name']!r} declares no role and is not a "
                             f"copper valuation")
        out.append(("valuation", v["name"], role))
    return sorted(out)


def _canonical(spec: dict, key: str):
    """One key of a spec in the form two specs are compared on. Order is kept where it
    numbers nodes or edges (sectors, regions, valuations, times) or decides precedence
    (bound and mask records); adjacency is a set. ``role`` is the bound roles of the SB
    sectors and valuations (the other keys carry labels only). An absent optional key is
    an empty list."""
    if key == "role":
        return _declared_roles(spec)
    value = spec.get(key)
    if key == "sectors":
        return [(s["name"], s["entity"], s.get("sub")) for s in value]
    if key == "valuations":
        return [v["name"] for v in value]
    if key in ("supply", "use"):
        return sorted((f, t) for f, tos in value.items() for t in tos)
    if key == "tradable":
        return sorted(value)
    if key == "absent":
        return sorted((r["sector"], r["region"]) for r in value or [])
    if key == "accounting":
        return sorted((r["from"], r["to"], bool(r["same_region"])) for r in value)
    if key in ("bounds", "masks"):
        return [{k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else v)
                 for k, v in record.items()} for record in (value or [])]
    return list(value)


def acc_spec_differences(a: dict, b: dict, keys) -> list:
    """The keys among *keys* on which acc specs *a* and *b* differ (see
    :func:`_canonical`).

    Raises
    ------
    ValueError
        If ``"role"`` is in *keys* and a spec declares no role for a label that the
        legacy binding does not know.
    """
    return [key for key in keys if _canonical(a, key) != _canonical(b, key)]


def require_compatible_acc(acc_registry, acc_id: str, version_a: int, version_b: int,
                           keys, *, context: str = "", remedy: str = "") -> None:
    """Raise unless two versions of an acc agree on the spec keys a consumer reads.

    Versions *version_a* and *version_b* of acc *acc_id* must agree on *keys*; every
    other key they differ in is logged at info level.

    Both specs are read from the input registry's snapshots (``acc_registry.resolve``,
    then :func:`read_acc_spec_dir`), so the format of a version (ODS files or
    ``acc.json``) does not count. ``"role"`` is a key like the others: where a consumer
    reads roles it is compared, and a version that declares none (v4 and older) is
    compared through the default role binding.

    Parameters
    ----------
    acc_registry : InputRegistry
        The ``acc`` :class:`~pysuto.input_registry.InputRegistry`.
    acc_id : str
        The acc id.
    version_a, version_b : int
        The two versions to compare.
    keys : iterable of str
        The keys the consumer reads: ``EDGE_UNIVERSE_KEYS`` (Stage 2 against its
        feed runs), ``EDGE_UNIVERSE_ROLE_KEYS`` (Stages 4 and 6 against the built
        acc) or ``ALL_SPEC_KEYS`` (Stages 2 and 3 against the built acc).
    context : str, optional
        The start of the message: what was compared.
    remedy : str, optional
        The end of the message: what to do.

    Raises
    ------
    ValueError
        If the two specs differ in a key of *keys*; the message names those keys.
    """
    if version_a == version_b:
        return
    a = read_acc_spec_dir(acc_registry.resolve(acc_id, version_a))
    b = read_acc_spec_dir(acc_registry.resolve(acc_id, version_b))
    context = context or f"acc {acc_id} v{version_a} and v{version_b}"
    breaking = acc_spec_differences(a, b, [k for k in ALL_SPEC_KEYS if k in keys])
    if breaking:
        raise ValueError(f"{context}; they differ in {breaking}"
                         + (f": {remedy}" if remedy else ""))
    ignored = []
    for key in (k for k in ALL_SPEC_KEYS if k not in keys):
        try:
            if _canonical(a, key) != _canonical(b, key):
                ignored.append(key)
        except ValueError:                  # undeclared roles: not compared, so no raise
            ignored.append(key)
    if ignored:
        get_logger("AccountingStructure").info(
            "%s; they differ in %s, which this check does not compare", context, ignored)


def check_feed_accs(feed_sidecars: dict, acc_registry: InputRegistry,
                    acc_entry: dict) -> None:
    """Check that every feed run was built on an acc compatible with Stage 2's acc entry.

    A feed built on another version of the acc passes when the two versions' specs
    agree on the keys that define the edge universe (``EDGE_UNIVERSE_KEYS``:
    sectors, regions, valuations, times, supply, use, tradable, accounting). A feed
    reads no bound, mask or role, so a difference there is logged at info level, and
    the format of a version (ODS files or acc.json) does not count.

    Parameters
    ----------
    feed_sidecars : dict
        ``{feed_run_id: sidecar}`` of the selected feed runs.
    acc_registry : InputRegistry
        The acc registry, whose ``vN/`` snapshots hold the specs compared.
    acc_entry : dict
        Stage 2's own acc input entry ``{id, version, ...}``.

    Raises
    ------
    KeyError
        If a feed sidecar records no ``parents.inputs.acc``.
    ValueError
        If a feed was built on another acc id, or on a version whose spec differs in an
        edge-universe key; the message names the feed run, both versions and the keys.
    """
    own = (acc_entry["id"], acc_entry["version"])
    for run_id, sidecar in feed_sidecars.items():
        ref = sidecar.get("parents", {}).get("inputs", {}).get("acc")
        if not ref:
            raise KeyError(f"feed run {run_id} records no parents.inputs.acc, so its acc "
                           f"cannot be checked against {own[0]} v{own[1]}")
        theirs = (ref["id"], ref["version"])
        if theirs == own:
            continue
        if theirs[0] != own[0]:
            raise ValueError(f"feed run {run_id} was built on acc {theirs[0]} "
                             f"v{theirs[1]}, this run uses acc {own[0]} v{own[1]}")
        require_compatible_acc(
            acc_registry, own[0], theirs[1], own[1], EDGE_UNIVERSE_KEYS,
            context=(f"feed run {run_id} was built on acc {own[0]} v{theirs[1]}, "
                     f"this run uses v{own[1]}"),
            remedy="rebuild the feed")


# =============================================================================
# RuleSet  — parsed admissibility rules from the rules ODS file
# =============================================================================

class RuleSet:
    """The four admissibility tables of an accounting structure.

    ``RuleSet(path)`` reads them from the rules ODS file; :meth:`from_tables` takes them
    in memory (the acc-spec path).

    Parameters
    ----------
    rules_file_path : str
        Path to the rules ODS file (sheets: Supply, Use, Trade, Accounting).

    Attributes
    ----------
    supply_pairs : set of tuple of str
        Valid Process/SB → Flow/SB sector pairs, as ``(sector_from, sector_to)``.
    use_pairs : set of tuple of str
        Valid Flow/SB → Process sector pairs, as ``(sector_from, sector_to)``.
    tradable_flows : set of str
        Sector names that are internationally tradable.
    accounting : dict
        Maps ``(entity_from, entity_to)`` to ``same_region`` (bool): whether the
        entity pair requires same-region placement.
    all_pairs : set of tuple of str
        Union of supply_pairs and use_pairs.
    """

    def __init__(self, rules_file_path: str):
        self._set_tables(*_rule_tables(_read_rules_ods(rules_file_path)))

    @classmethod
    def from_tables(cls,
                    supply_pairs: set,
                    use_pairs:    set,
                    tradable:     set,
                    accounting:   dict) -> "RuleSet":
        """Build a rule set from its four tables in memory.

        Parameters
        ----------
        supply_pairs, use_pairs : set of tuple of str
            ``(sector_from, sector_to)`` pairs of the supply and the use table.
        tradable : set of str
            The tradable flow sectors.
        accounting : dict
            Maps ``(entity_from, entity_to)`` to ``same_region`` (bool).

        Returns
        -------
        RuleSet
            The rule set with these tables.
        """
        obj = cls.__new__(cls)
        obj._set_tables(supply_pairs, use_pairs, tradable, accounting)
        return obj

    def _set_tables(self, supply_pairs, use_pairs, tradable, accounting) -> None:
        self.supply_pairs   = set(supply_pairs)
        self.use_pairs      = set(use_pairs)
        self.tradable_flows = set(tradable)
        self.accounting     = dict(accounting)
        self.all_pairs      = self.supply_pairs | self.use_pairs

    # ------------------------------------------------------------------

    def is_sector_pair_admissible(self, sector_from: str, sector_to: str) -> bool:
        """Whether the sector pair is in the supply or the use table.

        Parameters
        ----------
        sector_from, sector_to : str
            The sector of the origin and of the target node.

        Returns
        -------
        bool
            True when the pair is in ``all_pairs``.
        """
        return (sector_from, sector_to) in self.all_pairs

    def requires_same_region(
        self,
        sector_from:  str,
        sector_to:    str,
        entity_from:  str,
        entity_to:    str,
    ) -> bool:
        """Whether an edge between these sectors and entities must be same-region.

        The rule: an entity pair whose accounting row requires the same region is
        same-region; else a use edge (Flow/SB to Process) whose from-sector is a
        tradable flow may cross regions; every other edge is same-region.

        Parameters
        ----------
        sector_from, sector_to : str
            The sector of the origin and of the target node.
        entity_from, entity_to : str
            The entity of the origin and of the target node.

        Returns
        -------
        bool
            True when the edge must be same-region.
        """
        acc_same = self.accounting.get((entity_from, entity_to), True)
        if acc_same:
            return True

        # Accounting allows cross-region: only true for tradable-flow Use edges
        in_use = (sector_from, sector_to) in self.use_pairs
        if in_use and sector_from in self.tradable_flows:
            return False

        return True  # supply edges and non-tradable use edges stay same-region

    def summary(self) -> str:
        """Return the sizes of the four tables as one line.

        Returns
        -------
        str
            The line, with the counts of pairs, tradable flows and accounting rules.
        """
        return (
            f"RuleSet: {len(self.supply_pairs)} supply pairs, "
            f"{len(self.use_pairs)} use pairs, "
            f"{len(self.tradable_flows)} tradable flows, "
            f"{len(self.accounting)} accounting entity-pair rules"
        )


# =============================================================================
# EdgeBounds
# =============================================================================

class EdgeBounds:
    """
    Per-edge lower and upper bound vectors, aligned to an edge_index.

    Attributes
    ----------
    l : np.ndarray, shape (n_edges,)
        Lower bounds.  Default 0 unless overridden.
    u : np.ndarray, shape (n_edges,)
        Upper bounds.  Default DEFAULT_UPPER_BOUND unless overridden.
    n_exceptions : int
        Number of edges whose bounds differ from the default.
    """

    DEFAULT_LOWER: float = 0.0
    DEFAULT_UPPER: float = DEFAULT_UPPER_BOUND

    def __init__(self,
                 edge_index:  pd.DataFrame,
                 node_index:  pd.DataFrame,
                 bounds_df:   Optional[pd.DataFrame] = None):
        self.n_edges = len(edge_index)
        self.l = np.full(self.n_edges, self.DEFAULT_LOWER, dtype=float)
        self.u = np.full(self.n_edges, self.DEFAULT_UPPER, dtype=float)

        if bounds_df is not None and len(bounds_df) > 0:
            self._apply_rules(edge_index, node_index, bounds_df)

        non_default = (self.l != self.DEFAULT_LOWER) | (self.u != self.DEFAULT_UPPER)
        self.n_exceptions = int(non_default.sum())

    # ------------------------------------------------------------------

    def _normalise_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalise column names to lowercase snake_case for robustness."""
        df = df.copy()
        df.columns = [c.strip().lower() for c in df.columns]
        return df

    def _apply_rules(self,
                     edge_index: pd.DataFrame,
                     node_index: pd.DataFrame,
                     bounds_df:  pd.DataFrame) -> None:
        bounds_df = self._normalise_columns(bounds_df)

        ni = node_index.loc[edge_index["from_id"].values]
        nj = node_index.loc[edge_index["to_id"].values]

        sf = ni["sector"].values
        rf = ni["region"].values
        st = nj["sector"].values
        rt = nj["region"].values
        tm = edge_index["time"].values.astype(str)
        vl = edge_index["valuation"].values.astype(str)

        required_cols = {"sector_from", "sector_to", "valuation", "lower", "upper"}
        missing = required_cols - set(bounds_df.columns)
        if missing:
            raise ValueError(
                f"Bounds file is missing required columns: {missing}\n"
                f"Required: sector_from, sector_to, valuation, lower, upper\n"
                f"Optional: region_from, region_to, time"
            )

        for _, rule in bounds_df.iterrows():
            mask = np.ones(self.n_edges, dtype=bool)

            mask &= match_selector(sf, rule["sector_from"])
            mask &= match_selector(st, rule["sector_to"])
            mask &= match_selector(vl, rule["valuation"])

            if "region_from" in bounds_df.columns:
                mask &= match_selector(rf, rule["region_from"])
            if "region_to" in bounds_df.columns:
                mask &= match_selector(rt, rule["region_to"])
            if "time" in bounds_df.columns:
                mask &= match_selector(tm, rule["time"])

            if not mask.any():
                raise ValueError(
                    f"Bounds rule {rule.to_dict()} matches no edge of the structure "
                    f"(a misspelt sector, region, time or valuation?)"
                )

            if pd.notna(rule["lower"]) and str(rule["lower"]).strip() not in ("", "nan"):
                self.l[mask] = float(rule["lower"])
            if pd.notna(rule["upper"]) and str(rule["upper"]).strip() not in ("", "nan"):
                self.u[mask] = float(rule["upper"])

        crossed = int((self.l > self.u).sum())
        if crossed:
            raise ValueError(f"Bounds: {crossed} edge(s) have a lower bound above "
                             f"their upper bound")

    # ------------------------------------------------------------------

    def validate(self,
                 F: np.ndarray,
                 edge_index: pd.DataFrame,
                 raise_on_violation: bool = True,
                 ) -> pd.DataFrame:
        """Edges of *F* outside ``[l, u]`` as a report table (empty when none); raises
        ``ValueError`` listing them when *raise_on_violation*."""
        lo_viol  = F < self.l
        hi_viol  = F > self.u
        any_viol = lo_viol | hi_viol
        if not any_viol.any():
            return pd.DataFrame()

        viol_idx = np.where(any_viol)[0]
        report   = edge_index.iloc[viol_idx].copy()
        report["lower"]     = self.l[viol_idx]
        report["value"]     = F[viol_idx]
        report["upper"]     = self.u[viol_idx]
        report["violation"] = np.where(
            lo_viol[viol_idx], "below_lower",
            np.where(hi_viol[viol_idx], "above_upper", "")
        )
        if raise_on_violation:
            _cols = ["edge_id", "from_id", "to_id", "time", "valuation",
                     "lower", "value", "upper", "violation"]
            raise ValueError(
                f"{len(viol_idx)} edge(s) violate bounds.\n"
                f"{report[_cols].to_string(index=False)}"
            )
        return report

    def summary(self) -> str:
        neg_lower    = (self.l < 0).sum()
        finite_upper = np.isfinite(self.u).sum()
        return (
            f"EdgeBounds: {self.n_edges} edges | "
            f"{self.n_exceptions} exceptions | "
            f"{neg_lower} negative-lower | "
            f"{finite_upper} finite-upper"
        )


# =============================================================================
# AccountingStructure
# =============================================================================


# =============================================================================

class AccountingStructure:
    """The admissible node and edge space of a physical accounting system.

    The structure also holds the per-edge lower and upper bounds for the optimiser.
    Three ways build one.

    A) From an acc spec (see the module docstring)::

        acc = AccountingStructure.from_spec(spec, "toy", storage_dir="data/proc/acc")

    A') From ODS/Excel files — read into an acc spec, then built as A::

        acc = AccountingStructure(
            id             = "toy",
            root_file_path = "data/root.ods",
            rules_file_path= "data/rules.ods",
            bounds_file_path= "data/bounds.ods",  # optional
            storage_dir    = "data/proc/acc",      # optional
        )

    B) From a previously saved directory (``pysuto.acc_store``)::

        acc = acc_store.load("toy", storage_dir="data/proc/acc")

    Parameters
    ----------
    id : str
        Unique identifier for this structure.
    **kwargs
        ``root_file_path`` (str): path to the root ODS file (sheets: Sector_Entity,
        Region, Valuation, Time); ``rules_file_path`` (str): path to the rules ODS file
        (sheets: Supply, Use, Trade, Accounting); ``bounds_file_path`` (str, optional):
        path to the bounds ODS file; ``masks_file_path`` (str, optional): path to the
        masks CSV (default: ``masks.csv`` next to the root file); ``storage_dir``
        (str): directory for saving and loading the structure (default
        ``"data/proc/acc"``).

    Attributes
    ----------
    boundary_roles : dict
        ``{SB sector label: BoundaryRole}``.
    valuation_roles : object
        The labels bound to the ``content`` and ``gross`` roles.
    valuation : list of str
        The valuation axis, in edge order.
    """

    def __init__(self, id, **kwargs):
        self._set_identity(id, kwargs.get("storage_dir", DEFAULT_STORAGE_DIR))

        root_file   = kwargs.get("root_file_path",   None)
        rules_file  = kwargs.get("rules_file_path",  None)
        if root_file is None or rules_file is None:
            raise ValueError(
                "AccountingStructure(...) reads ODS files: give root_file_path= and "
                "rules_file_path=, or build from a spec with AccountingStructure.from_spec"
            )
        bounds_path = kwargs.get("bounds_file_path", None)
        if bounds_path is not None and not os.path.exists(bounds_path):
            raise FileNotFoundError(f"Bounds file not found: '{bounds_path}'")
        # Optional acc-local user masks (data/input/acc/<id>/current/masks.csv)
        masks_path = kwargs.get("masks_file_path", None)
        if masks_path is None:
            masks_path = os.path.join(os.path.dirname(root_file), "masks.csv")
        if not os.path.exists(masks_path):
            masks_path = None

        self.logger.info(f"Reading acc spec from: {root_file}, {rules_file}")
        self._init_from_spec(
            read_acc_spec_ods(root_file, rules_file, bounds_path, masks_path))

    # ------------------------------------------------------------------
    # Acc spec  (ADR 0046)
    # ------------------------------------------------------------------

    @classmethod
    def from_spec(cls,
                  spec:        dict,
                  id:          str,
                  *,
                  storage_dir: str = DEFAULT_STORAGE_DIR) -> "AccountingStructure":
        """Build the structure an acc spec declares (keys in the module docstring).

        Parameters
        ----------
        spec : dict
            The acc spec, e.g. from :func:`read_acc_spec_json` or
            :func:`read_acc_spec_ods`.
        id : str
            Unique identifier for this structure.
        storage_dir : str
            Directory for saving/loading the structure (default ``"data/proc/acc"``).

        Raises
        ------
        KeyError
            If a required key is missing, at the top level or in an entry (the message
            names it).
        ValueError
            If a key is unknown, a rule names a sector or entity that no sector entry
            declares, an axis is empty, a region, valuation or time is duplicated, or a
            role binding breaks ADR 0034 (see ``_bind_roles``).
        TypeError
            If a label is not a string, an entry is not a dict, or a ``same_region``
            is not a bool.
        """
        obj = cls.__new__(cls)
        obj._set_identity(id, storage_dir)
        obj._init_from_spec(spec)
        return obj

    def _set_identity(self, id, storage_dir: str) -> None:
        self.id          = id or "accounting_structure"
        self.storage_dir = storage_dir
        self.logger      = get_logger(self.__class__.__name__)

    def _init_from_spec(self, spec: dict) -> None:
        _validate_spec(spec)
        self._set_root(spec)
        self.ruleset = RuleSet.from_tables(*_rule_tables(spec))
        self.logger.info(self.ruleset.summary())
        self._build(bounds=spec.get("bounds"), masks=spec.get("masks"))

    def _build(self, bounds: Optional[list], masks: Optional[list]) -> None:
        """Steps 3–6 of the build: indices and tensors, the
        bounds and user-mask records of the spec (``None`` = none declared), the masks."""
        # ── 3. Build indices and tensors ──────────────────────────────
        self._build_node_index()
        self._build_dim_indices()

        # Count theoretical edges BEFORE applying rules
        n_theoretical = (
            self.n_nodes * self.n_nodes
            * len(self.time_range)
            * len(self.valuation)
        )

        pairs           = node_pair_table(self.ruleset, self.node_index)
        n_node_pairs    = pairs.n_rule_pairs
        self.edge_index = edge_index_from_pairs(pairs, self.time_range, self.valuation)
        self.n_edges    = len(self.edge_index)

        # Report edge reduction
        n_after_node_rules = n_node_pairs * len(self.time_range) * len(self.valuation)
        self._report_reduction(n_theoretical, n_after_node_rules, self.n_edges)

        # ── 4. Bounds ─────────────────────────────────────────────────
        self._set_bounds(bounds)

        # ── 5. Structural edge masks (for ConstraintEngine) ───────────
        self._build_edge_masks()

        # ── 6. Optional acc-local user masks ──────────────────────────
        self._set_user_masks(masks)

        self.logger.info(
            f"AccountingStructure '{self.id}' initialised: "
            f"{self.n_nodes} nodes, {self.n_edges} admissible edges"
        )

    def _set_root(self, spec: dict) -> None:
        """Node universe = the spec's ``sectors`` × ``regions`` less its ``absent`` pairs;
        time and valuation axes; the role bindings (validated, see ``_bind_roles``)."""
        sectors, regions = spec["sectors"], spec["regions"]
        self.boundary_roles, self.valuation_roles = _bind_roles(sectors, spec["valuations"])
        absent = {(r["sector"], r["region"]) for r in spec.get("absent") or []}
        self.root_nodes = pd.DataFrame(
            [(s["name"], s["entity"], region, s.get("sub"))
             for s in sectors for region in regions if (s["name"], region) not in absent],
            columns=["sector", "entity", "region", "entity_sub"],
        )
        self.time_range = list(spec["times"])
        self.valuation  = [v["name"] for v in spec["valuations"]]

        self.logger.info(
            f"  Root: {len(sectors)} sectors × {len(regions)} regions = "
            f"{len(self.root_nodes)} node definitions | "
            f"{len(self.time_range)} time points | "
            f"{len(self.valuation)} valuations"
        )

    # ------------------------------------------------------------------
    # Edge-reduction report
    # ------------------------------------------------------------------

    def _report_reduction(
        self,
        n_theoretical:     int,
        n_after_node_rules: int,
        n_admissible:       int,
    ) -> None:
        def pct(a, b):
            return f"{100*a/b:.1f}%" if b else "N/A"

        lines = [
            "",
            "┌─────────────────────────────────────────────────────────┐",
            "│              Edge-space reduction report                │",
            "├─────────────────────────────────────────────────────────┤",
            f"│  Theoretical (all node-pairs × T × V) : {n_theoretical:>12,d}  │",
            f"│  After node-pair rules                : {n_after_node_rules:>12,d}  │"
            f"  ({pct(n_after_node_rules, n_theoretical)} of theoretical)",
            f"│  After all rules (admissible)         : {n_admissible:>12,d}  │"
            f"  ({pct(n_admissible, n_theoretical)} of theoretical)",
            f"│  Reduction from node-pair to final    : "
            f"{n_after_node_rules - n_admissible:>12,d}  │"
            f"  ({pct(n_after_node_rules - n_admissible, n_after_node_rules)} additional removal)",
            "└─────────────────────────────────────────────────────────┘",
        ]
        report = "\n".join(lines)
        self.logger.info(report)

    # ------------------------------------------------------------------
    # Bounds  (records with the bounds file's column names)
    # ------------------------------------------------------------------

    def _set_bounds(self, records: Optional[list]) -> None:
        if records:
            self.logger.info(f"  Loaded {len(records)} bound rule(s).")
        self.bounds = EdgeBounds(
            edge_index=self.edge_index,
            node_index=self.node_index,
            bounds_df=pd.DataFrame(records) if records else None,
        )
        self.logger.info(self.bounds.summary())

    # ------------------------------------------------------------------
    # Structural edge masks  (used by ConstraintEngine)
    # ------------------------------------------------------------------

    def _build_edge_masks(self) -> None:
        """
        Populate ``self.masks`` with the built-in structural masks.

        All masks have shape ``(n_edges,)`` and are aligned to ``self.edge_index``.
        Built-in names:

          supply       — (sector_from, sector_to) in ruleset.supply_pairs
          use          — (sector_from, sector_to) in ruleset.use_pairs
          tradable     — sector_from in ruleset.tradable_flows
          sb           — entity_to == "SB" (system-boundary endpoint)
          cross_region — region_from != region_to (trade edges; the edge scope
                         for bilateral feeds, which must never inform domestic
                         edges — mapped self-trade exclusion, ADR 0014)

        User-defined masks are layered on top by ``_set_user_masks`` (acc-local)
        and ``apply_mask_overlay`` (separate mask input kind).
        """
        self.masks: dict[str, np.ndarray] = structural_masks(
            self.ruleset, self.edge_index, self.node_index)

    # ------------------------------------------------------------------
    # User-mask API
    # ------------------------------------------------------------------

    def register_mask(self, name: str, mask) -> None:
        """Add or overwrite a named mask. Public API: the way to add a mask in code.

        Parameters
        ----------
        name : str
            The mask name.
        mask : numpy.ndarray or callable
            A boolean array of shape ``(n_edges,)``, or a callable receiving the
            expanded edge index (with ``sector_from``, ``region_from``, etc. columns)
            and returning a boolean array.
        """
        arr = coerce_mask(name, mask, self.edge_index, self.node_index, self.n_edges)
        if name in self.masks:
            self.logger.warning("register_mask: overwriting existing mask %r", name)
        self.masks[name] = arr
        self.logger.info("register_mask: %r → %d / %d edges",
                         name, int(arr.sum()), self.n_edges)

    def apply_mask_overlay(self, csv_path: str) -> None:
        """Load a masks CSV and merge it into ``self.masks``.

        Public API: the way to apply a mask of the separate ``mask`` input kind to a
        built structure.

        Existing entries with the same name are overwritten (separate-kind
        overlay beats acc-local definitions). Used to apply a mask from the
        separate ``mask`` input kind on top of acc-local masks.

        Parameters
        ----------
        csv_path : str
            Path of the masks CSV.

        Raises
        ------
        FileNotFoundError
            If *csv_path* does not exist.
        """
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Mask overlay file not found: {csv_path!r}")
        resolved = MaskRuleSet.from_csv(csv_path).resolve(
            self.edge_index, self.node_index
        )
        for name, arr in resolved.items():
            if name in self.masks:
                self.logger.info("apply_mask_overlay: overriding mask %r from %s",
                                 name, csv_path)
            self.masks[name] = arr

    def _set_user_masks(self, records: Optional[list]) -> None:
        """Resolve the acc-local user-mask records (``masks.csv`` rows, or the spec's
        ``masks``) and merge them into ``self.masks``.

        Called once at the end of the build; ``None`` or no records is a no-op. The
        names are recorded in ``user_mask_names`` so :meth:`save` can persist them —
        :meth:`load` never sees the records again.
        """
        self.user_mask_names: list[str] = []
        if not records:
            return

        self.logger.info("Loading %d user-mask rule(s)", len(records))
        resolved = MaskRuleSet.from_records(records).resolve(
            self.edge_index, self.node_index
        )
        for name, arr in resolved.items():
            if name in self.masks:
                self.logger.warning("masks.csv: overriding built-in mask %r", name)
            self.masks[name] = arr
            self.user_mask_names.append(name)

    # ------------------------------------------------------------------
    # Convenience properties for ConstraintBuilder
    # ------------------------------------------------------------------

    @property
    def l(self) -> np.ndarray:
        """Return the lower bound of every edge.

        Returns
        -------
        numpy.ndarray
            The lower bounds, one per edge, in ``edge_index`` order.
        """
        return self.bounds.l

    @property
    def u(self) -> np.ndarray:
        """Return the upper bound of every edge.

        Returns
        -------
        numpy.ndarray
            The upper bounds, one per edge, in ``edge_index`` order.
        """
        return self.bounds.u

    # ------------------------------------------------------------------
    # Node index
    # ------------------------------------------------------------------

    def _build_node_index(self):
        self.node_to_id = {}
        self.id_to_node = {}
        entity_sub_by_id = {}
        has_sub = "entity_sub" in self.root_nodes.columns
        node_id = 0
        for _, node in self.root_nodes.iterrows():
            key = (node["sector"], node["entity"], node["region"])
            if key not in self.node_to_id:
                self.node_to_id[key] = node_id
                self.id_to_node[node_id] = key
                if has_sub:
                    sub = node["entity_sub"]
                    # a missing label is None whatever the pandas string dtype stores
                    entity_sub_by_id[node_id] = None if pd.isna(sub) else sub
                node_id += 1

        self.n_nodes  = node_id
        self.n_timeps = len(self.time_range)
        self.n_valtns = len(self.valuation)
        self.node_index = pd.DataFrame.from_dict(
            self.id_to_node, orient="index", columns=["sector", "entity", "region"]
        )
        if has_sub:
            self.node_index["entity_sub"] = pd.Series(entity_sub_by_id, dtype=object)
        else:
            self.node_index["entity_sub"] = None
        self.logger.info(f"Total nodes: {self.n_nodes}")

    def _build_dim_indices(self):
        self.time_to_idx = {t: i for i, t in enumerate(self.time_range)}
        self.val_to_idx  = {v: i for i, v in enumerate(self.valuation)}

    # ------------------------------------------------------------------
    # Lookup helpers
    # ------------------------------------------------------------------

    def decode_node(self, node_id: int):
        """Return the node of an id.

        Parameters
        ----------
        node_id : int
            The node id.

        Returns
        -------
        object
            The node, as the key of ``node_to_id``.
        """
        return self.id_to_node[node_id]

    @cached_property
    def edge_meta(self) -> pd.DataFrame:
        """``edge_index`` joined with ``node_index`` attributes on both endpoints.

        Columns: ``edge_id, from_id, to_id, time, valuation`` plus
        ``from_<attr>`` and ``to_<attr>`` for every column in ``node_index``
        (``sector, entity, region`` and ``entity_sub`` if present).
        Computed once per instance.
        """
        ei = self.edge_index.reset_index(drop=True)
        ni_from = self.node_index.loc[ei["from_id"].values].reset_index(drop=True)
        ni_to   = self.node_index.loc[ei["to_id"].values].reset_index(drop=True)
        ni_from = ni_from.add_prefix("from_")
        ni_to   = ni_to.add_prefix("to_")
        return pd.concat([ei, ni_from, ni_to], axis=1)

    def edge_labels(self) -> pd.Series:
        """Readable label of every edge, indexed by ``edge_id``.

        The label reads ``Sector|Region → Sector|Region (Valuation)``. The year is left
        out, so one label names the edge in every period; read ``time`` from
        :attr:`edge_meta`.

        Returns
        -------
        pandas.Series
            The labels, indexed by ``edge_id``.
        """
        em = self.edge_meta
        return pd.Series(
            (em["from_sector"] + "|" + em["from_region"] + " → " + em["to_sector"]
             + "|" + em["to_region"] + " (" + em["valuation"] + ")").to_numpy(),
            index=pd.Index(em["edge_id"].to_numpy(), name="edge_id"), name="edge")

    @cached_property
    def edge_template_code(self) -> np.ndarray:
        """Return the time-invariant template id of every global edge.

        The array has length ``E`` and follows ``edge_index`` order.

        Two edges that differ **only** in ``time`` share one code: the template
        key is ``(from_id, to_id, valuation)`` (the node ids are time-independent
        — see :func:`~pysuto.admissibility.edge_index_from_pairs`). This is the
        single home for the cross-year edge identity used by the solver's
        warm-start carry-forward (``a_prior(t) = a_post(t-1)``) and by the solver
        diagnostics.
        """
        ei = self.edge_index
        codes, _ = pd.factorize(
            pd.Series(zip(ei["from_id"].to_numpy(),
                          ei["to_id"].to_numpy(),
                          ei["valuation"].to_numpy()))
        )
        return np.asarray(codes, dtype=np.int64)

    def warm_start_gather(self, cols_prev: np.ndarray,
                          cols_cur: np.ndarray) -> np.ndarray:
        """Return the gather index that carries the previous period's values forward.

        The alignment is by template: ``value_cur[i] := value_prev[g[i]]`` carries the
        same ``(from_id, to_id, valuation)`` template forward. ``g[i] == -1`` marks a
        current-period template with no counterpart in ``cols_prev`` (a new edge),
        for which the caller must fall back to the cold prior. When the two
        periods share an identical template order, ``g`` is the identity ``arange``:
        the carry-forward is positional.

        Parameters
        ----------
        cols_prev, cols_cur : numpy.ndarray
            The global edge ids of the previous and of the current period.

        Returns
        -------
        numpy.ndarray
            ``g``, an int64 array of length ``len(cols_cur)``.
        """
        code = self.edge_template_code
        prev_pos = {int(c): i for i, c in enumerate(code[np.asarray(cols_prev)])}
        return np.fromiter(
            (prev_pos.get(int(c), -1) for c in code[np.asarray(cols_cur)]),
            dtype=np.int64, count=len(cols_cur),
        )


