"""api_surface.py
================
The selection rule behind the API reference of the documentation site
(``docs/site/conf.py`` calls it; ``tests/test_api_surface.py`` runs it without Sphinx).

* ``parse_module_reference`` reads the *Public API* column of the module reference in
  ``docs/architecture.md``.
* ``surface`` resolves those names, with the ``__all__`` of their modules, to the
  documented path of each class, function and constant. A leading underscore in any
  part of a path, and the application's ``scripts/``, are never documented.
* ``api_pages`` and ``api_index`` write the MyST source of the reference, one page per row.
* ``read_exclusions`` and ``exclusion_patterns`` give the names that the docstring check
  skips, one file per docstring unit (``UNITS``) in ``docs/site/api_exclusions/``;
  ``stale_exclusions`` finds the names that pass the check and so no longer belong there.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

PACKAGE = "pysuto"

@dataclass(frozen=True)
class Unit:
    """A docstring unit: ``id`` names its exclusion file, ``title`` heads the reference's
    index and ``rows`` are the keys of the module reference it owns (a package row covers
    its sub-keys)."""

    id    : str
    title : str
    rows  : tuple


# The docstring units: each docstring ticket owns one and empties its file.
UNITS = {u.id: u for u in (
    Unit("input-layer", "Input layer",
         ("acc", "admissibility", "acc_store", "conc", "feed", "feedpipe", "unc", "meta",
          "registry", "input_registry", "case", "logging", "config", "masks")),
    Unit("stages-2-3", "Stages 2 and 3",
         ("relation", "flow_node_balance", "collector", "agg", "impute", "constraints",
          "lp")),
    Unit("stages-4-5-drivers", "Stages 4 and 5 and the drivers",
         ("knobs", "stages", "compare", "pipeline", "__main__", "layout", "steps",
          "commands", "period", "optrun", "solver", "qp", "clarabel_backend", "uncprop",
          "posterior")),
    Unit("stage-6-diag-toy", "Stage 6, diagnostics and toy",
         ("tidyview", "blocks", "psut", "piot", "diag", "tutorial")),
)}


@dataclass(frozen=True)
class Row:
    """One row of the module reference: ``key`` is the dotted path under ``pysuto`` and
    ``names`` the tokens of its *Public API* cell, in column order."""

    key   : str
    names : tuple


@dataclass(frozen=True)
class Entry:
    """One documented name: its ``path``, its ``kind`` (``class``, ``function`` or
    ``data``) and the ``row`` key it is documented under."""

    path : str
    kind : str
    row  : str


def parse_module_reference(text: str) -> list:
    """Return the ``Row`` of every library file or package in the module reference.

    A row whose file column links outside ``src/pysuto/`` (the application) is not read,
    a cell with two files gives one row each, and a token with a placeholder
    (``check_<chapter>_<n>``) is dropped.
    """
    body = text[text.index("## Module reference"):text.index("## Import direction")]
    rows = []
    for line in body.splitlines():
        cells = re.split(r"(?<!\\)\|", line)
        if len(cells) < 4 or "](../src/pysuto/" not in cells[1]:
            continue
        names = []
        cell = re.sub(r"\([^)]*\)", "", cells[2])      # "(from `masks`)" names no API
        for token in re.findall(r"`([^`]+)`", cell):
            if "<" in token:
                continue
            match = re.match(r"[\w.]+", token.replace("\\", ""))
            if match and match.group(0) not in names:
                names.append(match.group(0))
        for target in re.findall(r"\]\(\.\./src/pysuto/([^)]+)\)", cells[1]):
            key = target.rstrip("/")
            key = key[:-3] if key.endswith(".py") else key
            rows.append(Row(key.replace("/", "."), tuple(names)))
    return rows


@lru_cache(maxsize=None)
def _defined_names(module_name: str) -> frozenset:
    """Names that a module's own source binds at the top level."""
    path = getattr(importlib.import_module(module_name), "__file__", None)
    if not path or not path.endswith(".py"):
        return frozenset()
    found = set()
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, ast.Assign):
            found.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            found.add(node.target.id)
    return frozenset(found)


def _kind(obj) -> str:
    if inspect.ismodule(obj):
        return "module"
    if inspect.isclass(obj):
        return "class"
    if inspect.isroutine(obj):
        return "function"
    return "data"


def _row_names(row: Row, module) -> list:
    """The names of a row: its column, then the ``__all__`` names the column lacks."""
    names = list(row.names)
    for name in getattr(module, "__all__", ()):
        if name not in names:
            names.append(name)
    return names


def surface(rows: Sequence[Row]) -> list:
    """Return the ``Entry`` of every documented name, in the order of the rows.

    A name resolves to the module that defines it among the row's module and the
    submodules the row names, else to the row's module that has it (a package's
    re-export). A class or function that two rows name is documented under the first.
    Raises ``ValueError`` listing every name that does not resolve.
    """
    entries, unresolved, seen = [], [], set()
    for row in rows:
        if any(part.startswith("_") for part in row.key.split(".")):
            continue
        module = importlib.import_module(f"{PACKAGE}.{row.key}")
        names = _row_names(row, module)
        subs = []
        for name in names:
            if "." in name:
                continue
            spec = (importlib.util.find_spec(f"{module.__name__}.{name}")
                    if hasattr(module, "__path__") else None)
            if spec is not None or inspect.ismodule(getattr(module, name, None)):
                subs.append(name)
        for name in names:
            if name.startswith("_") or name in subs:
                continue
            found = _resolve(module, name, subs)
            if found is None:
                unresolved.append(f"{row.key}: {name}")
                continue
            path, obj = found
            kind = _kind(obj)
            if kind == "module" or any(p.startswith("_") for p in path.split(".")):
                continue
            if kind in ("class", "function"):
                if id(obj) in seen:
                    continue
                seen.add(id(obj))
            entries.append(Entry(path, kind, row.key))
    if unresolved:
        raise ValueError("names of the module reference that do not resolve: "
                         + "; ".join(unresolved))
    return entries


def _resolve(module, name: str, subs: Sequence[str]):
    """``(path, object)`` of ``name`` for a row on ``module``, or ``None``."""
    if "." in name:
        sub, attr = name.split(".", 1)
        try:
            holder = importlib.import_module(f"{module.__name__}.{sub}")
        except ImportError:
            return None
        return (f"{holder.__name__}.{attr}", getattr(holder, attr)) \
            if hasattr(holder, attr) else None
    holders = [module] + [importlib.import_module(f"{module.__name__}.{s}")
                          if hasattr(module, "__path__") else getattr(module, s)
                          for s in subs]
    for holder in holders:
        if name in _defined_names(holder.__name__):
            return f"{holder.__name__}.{name}", getattr(holder, name)
    for holder in holders:
        if hasattr(holder, name):
            return f"{holder.__name__}.{name}", getattr(holder, name)
    return None


def unit_of(row_key: str) -> str:
    """Return the id of the docstring unit that owns a row of the module reference.

    Raises ``ValueError`` for a row that no unit lists, so that a new row gets an owner.
    """
    top = row_key.split(".")[0]
    for unit, spec in UNITS.items():
        if top in spec.rows:
            return unit
    raise ValueError(f"the module reference row {row_key!r} belongs to no docstring unit")


def api_pages(entries: Sequence[Entry]) -> dict:
    """Return ``{page name: MyST source}``, one page per row of the module reference.

    Each name sits in an ``eval-rst`` block, because a docstring is reStructuredText. A
    class lists its public members (``:undoc-members:`` puts the undocumented ones in front
    of the docstring check); a function and a constant list themselves.
    """
    by_row: dict = {}
    for entry in entries:
        by_row.setdefault(entry.row, []).append(entry)
    pages = {}
    for row, items in by_row.items():
        out = [f"# `{PACKAGE}.{row}`", ""]
        for item in items:
            body = {"class": [":members:", ":undoc-members:"], "function": [],
                    "data": [":no-value:"]}[item.kind]
            directive = {"class": "autoclass", "function": "autofunction",
                         "data": "autodata"}[item.kind]
            out += ["```{eval-rst}", f".. {directive}:: {item.path}"]
            out += [f"   {option}" for option in body] + ["```", ""]
        pages[row] = "\n".join(out)
    return pages


def api_index(entries: Sequence[Entry]) -> str:
    """Return the MyST source of the reference's index: a toctree per docstring unit."""
    rows = []
    for entry in entries:
        if entry.row not in rows:
            rows.append(entry.row)
    out = ["# API reference", "",
           "The public surface of the library: the names of the module reference in the",
           "Method page, with the `__all__` of their modules. A name with a leading",
           "underscore is internal.", ""]
    for unit, spec in UNITS.items():
        mine = [r for r in rows if unit_of(r) == unit]
        if mine:
            out += ["```{toctree}", f":caption: {spec.title}", ":maxdepth: 1", ""]
            out += mine + ["```", ""]
    return "\n".join(out)


def read_exclusions(folder) -> dict:
    """Return ``{unit id: [qualified name, ...]}`` from the ``<unit>.txt`` files of a
    folder. A line holds one name; ``#`` starts a comment and a blank line is skipped."""
    found = {}
    for path in sorted(Path(folder).glob("*.txt")):
        names = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                names.append(line)
        found[path.stem] = names
    return found


def exclusion_patterns(names: Sequence[str]) -> list:
    """Return the regular expressions that skip each name and its members.

    ``numpydoc_validation_exclude`` takes these: ``pysuto.acc.RuleSet`` matches itself
    and ``pysuto.acc.RuleSet.<member>``, no neighbour of a longer name.
    """
    return ["^%s(\\.|$)" % re.escape(name) for name in names]


def stale_exclusions(names: Sequence[str], fails) -> list:
    """Return the excluded names that pass the check and so can leave their file.

    ``fails(name)`` says whether the name or one of its members breaks the check.
    """
    return [name for name in names if not fails(name)]


def breaks_check(path: str, checks) -> bool:
    """Whether a documented name, or a public member of a class, fails a numpydoc check.

    ``checks`` is the set of numpydoc error codes the build enforces (imports numpydoc).
    """
    from numpydoc.validate import validate

    module, _, attr = path.rpartition(".")
    obj = getattr(importlib.import_module(module), attr)
    paths = [path]
    if inspect.isclass(obj):
        paths += [f"{path}.{n}" for n, v in vars(obj).items()
                  if not n.startswith("_") and (callable(v) or isinstance(v, property))]
    return any(code in checks for p in paths for code, _ in validate(p)["errors"])
