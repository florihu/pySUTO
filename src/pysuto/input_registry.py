"""
input_registry.py
=================
Per-kind versioned snapshot store for pySUTO inputs (``feed`` raw sources,
``acc`` definitions, ``params`` CSVs, ``mask`` overlays).

On-disk layout per kind::

    data/input/<kind>/
    ├── registry.json
    └── <id>/
        ├── current/       ← live working copy (user edits here)
        ├── v1/            ← snapshot; unchanged files = hardlinks to the prior snapshot
        └── v2/

When :meth:`InputRegistry.initialize` runs, the registry hashes the
*load-bearing* files in each ``<id>/current/`` and compares them
against the latest snapshot.  If anything changed, ``v_{N+1}/`` is
materialised: every file in ``current/`` is either hardlinked from
the prior version (if unchanged) or copied fresh.

Output runs reference inputs by ``(id, version)`` tuples in their
per-run ``metadata.json``, so this is the authoritative source for
assumption-change auditing.

``current/`` must never share an inode with a snapshot: a truncating
write to the live copy (``to_csv``, ``open(..., "w")``) would then rewrite
every snapshot linked to it and silently destroy the history the recorded
hashes vouch for.  The 2026 migration materialised ``v1/`` as hardlinks
*back to* ``current/`` and every later snapshot linked "unchanged" files
onward, so :meth:`initialize` first gives each file under ``current/`` a
private inode (copy-and-replace when its link count exceeds one).
Snapshots may still share inodes among themselves — nothing writes there.

Load-bearing files (changes trigger a version bump):

* ``params/<id>/`` — ``params.csv``, plus ``parents.json`` where a builder
                     records what it was built from
* ``acc/<id>/``    — ``root.ods``, ``bounds.ods``, ``rules.ods``, ``masks.csv``
                     (``masks.csv`` optional; absent file hashes to empty), plus
                     ``acc.json`` where an id declares its acc spec in one file
* ``mask/<id>/``   — ``rules.csv`` (separate-kind mask overlay)
* ``feed/<id>/``   — per-feed declared list, or default = "every file in
  ``current/`` whose suffix is not ``.bib`` / ``.md``".
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pysuto._provenance import now_iso, sha256_file, short_code
from pysuto.logging import get_logger
from pysuto.meta import DataFeedMetadata

_log = get_logger("input_registry")


_KINDS = ("feed", "acc", "params", "mask")

# The acc's optional user masks: named edge subsets, so an acc version differing from
# another only in this file has the same edge index (#53).
ACC_MASKS = "masks.csv"

# The ODS/CSV format of an acc spec (ADR 0046): its four files.
ACC_ODS_FILES: tuple[str, ...] = ("root.ods", "bounds.ods", "rules.ods", ACC_MASKS)

_DEFAULT_LOAD_BEARING: dict[str, tuple[str, ...]] = {
    "params": ("params.csv",),
    "acc":    ACC_ODS_FILES,
    "mask":   ("rules.csv",),
    # "feed" handled in InputRegistry._load_bearing_files
}

_FEED_IGNORE_SUFFIXES = (".bib", ".md")

# A params builder may record its parents — the runs and inputs it read, in a
# sidecar's vocabulary (#53). Load-bearing only where present, so the ids without
# one keep their hashes and are not re-versioned.
PARAMS_PARENTS = "parents.json"

# An acc id may declare its whole structure in one acc.json instead of the four files
# above (#57, ADR 0046). Load-bearing where present, for the same reason: the hashes
# are compared as whole dicts, so an "acc.json": "" key would re-version every acc id.
ACC_SPEC = "acc.json"


def _hash_files(root: Path, names: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        p = root / name
        out[name] = sha256_file(p) if p.is_file() else ""
    return out


# ──────────────────────────────────────────────────────────────────────
# Single-kind registry
# ──────────────────────────────────────────────────────────────────────

class InputRegistry:
    """Versioned snapshot store for one input kind.

    Parameters
    ----------
    kind : str
        ``"feed"``, ``"acc"``, ``"params"`` or ``"mask"``.
    root : pathlib.Path or str, default "data/input"
        The directory that holds the ``<kind>/`` subtree.
    feed_load_bearing : dict of str to list of str, optional
        ``{feed_id: [filenames]}``, read only when ``kind == "feed"``. An id absent
        from the mapping falls back to the "every file except ``*.bib`` and ``*.md``"
        convention.

    Raises
    ------
    ValueError
        If the kind is unknown.
    """

    def __init__(
        self,
        kind: str,
        root: Path | str = Path("data/input"),
        feed_load_bearing: dict[str, list[str]] | None = None,
    ) -> None:
        if kind not in _KINDS:
            raise ValueError(f"Unknown input kind: {kind!r}; expected one of {_KINDS}")
        self.kind = kind
        self.root = Path(root) / kind
        self._feed_load_bearing = feed_load_bearing or {}
        self._index_path = self.root / "registry.json"
        self._index: dict[str, dict] = {}
        self._pins: dict[str, int] = {}
        self._load_index()

    # ── public API ────────────────────────────────────────────────────

    def initialize(
        self,
        label_overrides: dict[str, str] | None = None,
        pins: dict[str, int] | None = None,
    ) -> "InputRegistry":
        """Bump the version of each id whose load-bearing ``current/`` files changed.

        The pins are stored on the instance, so later :meth:`resolve` and :meth:`entry`
        calls honour them. A pin does not affect a bump decision.

        Parameters
        ----------
        label_overrides : dict of str to str, optional
            A label by id; it replaces the label the registry derives.
        pins : dict of str to int, optional
            A version by id.

        Returns
        -------
        InputRegistry
            This registry.

        Raises
        ------
        KeyError
            If a pin names an id or version that is not registered.
        FileNotFoundError
            If a pinned version's ``v{N}/`` snapshot no longer exists.
        """
        self._pins = dict(pins or {})
        label_overrides = label_overrides or {}

        self.root.mkdir(parents=True, exist_ok=True)
        for child in sorted(self.root.iterdir()):
            if not child.is_dir():
                continue
            if not (child / "current").is_dir():
                continue
            self._maybe_bump(child.name, label_overrides.get(child.name))

        self._save_index()
        for id, version in self._pins.items():
            self._require_entry(id)
            self._require_version(id, version)
            snapshot = self.root / id / f"v{version}"
            if not snapshot.is_dir():
                raise FileNotFoundError(f"input/{self.kind}/{id}: pinned v{version} is "
                                        f"registered but {snapshot} is gone")
        return self

    def resolve(self, id: str, version: int | None = None) -> Path:
        """Return the absolute path of ``<root>/<id>/v{version}/``.

        Parameters
        ----------
        id : str
            The input id.
        version : int, optional
            The version; the pin of the id, else the latest version, when omitted.

        Returns
        -------
        pathlib.Path
            The snapshot directory.

        Raises
        ------
        KeyError
            If the id or the version is not registered.
        """
        rec = self._require_entry(id)
        v = self._effective_version(id, version, rec)
        self._require_version(id, v)
        return (self.root / id / f"v{v}").resolve()

    def entry(self, id: str, version: int | None = None) -> dict:
        """Return the registry entry in the form that a run's ``metadata.json`` embeds.

        Parameters
        ----------
        id : str
            The input id.
        version : int, optional
            The version; the pin of the id, else the latest version, when omitted.

        Returns
        -------
        dict
            ``{id, version, date, code, label}``.

        Raises
        ------
        KeyError
            If the id or the version is not registered.
        """
        rec = self._require_entry(id)
        v = self._effective_version(id, version, rec)
        v_rec = self._require_version(id, v)
        return {
            "id":      id,
            "version": v,
            "date":    v_rec["date"],
            "code":    v_rec["code"],
            "label":   rec["label"],
        }

    def latest_version(self, id: str) -> int:
        """Return the latest version number of an id.

        Parameters
        ----------
        id : str
            The registered id.

        Returns
        -------
        int
            The number of the newest snapshot.

        Raises
        ------
        KeyError
            If the id is not registered.
        """
        return self._require_entry(id)["versions"][-1]["version"]

    def pending(self) -> dict[str, int | None]:
        """List the ids whose ``current/`` differs from their latest snapshot.

        The method is read-only: it writes no index entry and no ``vN/``;
        :meth:`initialize` does that.

        Returns
        -------
        dict of str to int or None
            The version of the latest snapshot by id; ``None`` for an id that was
            never registered.
        """
        out: dict[str, int | None] = {}
        if not self.root.is_dir():
            return out
        for child in sorted(self.root.iterdir()):
            if not (child / "current").is_dir():
                continue
            versions = self._index.get(child.name, {}).get("versions", [])
            if not versions or versions[-1]["hashes"] != self._current_hashes(child.name):
                out[child.name] = versions[-1]["version"] if versions else None
        return out

    def ids(self) -> list[str]:
        """Return the registered ids.

        Returns
        -------
        list of str
            The ids, sorted.
        """
        return sorted(self._index.keys())

    # ── internal: bump logic ──────────────────────────────────────────

    def _maybe_bump(self, id: str, label_override: Optional[str]) -> None:
        current = self.root / id / "current"
        n_shared = self._privatise_current(current)
        if n_shared:
            _log.warning(
                "input/%s/%s: %d file(s) under current/ shared an inode with a "
                "snapshot — given a private copy (an in-place write would have "
                "rewritten history)", self.kind, id, n_shared)
        new_hashes = self._current_hashes(id)

        rec = self._index.get(id, {"label": "", "versions": []})
        prior_versions = rec["versions"]
        prior_hashes = prior_versions[-1]["hashes"] if prior_versions else None

        if prior_hashes == new_hashes and prior_versions:
            # No load-bearing change — possibly refresh label.
            if label_override and rec["label"] != label_override:
                rec["label"] = label_override
                self._index[id] = rec
            return

        new_version = prior_versions[-1]["version"] + 1 if prior_versions else 1
        v_dir = self.root / id / f"v{new_version}"
        if v_dir.exists():
            raise FileExistsError(f"input/{self.kind}/{id}: {v_dir} exists but the index "
                                  f"does not register v{new_version}")
        # Snapshot beside the final name and rename: a failure (disk full) leaves only
        # ``vN.tmp``, which the next run replaces, never a partial ``vN/`` (#279).
        tmp_dir = v_dir.with_name(v_dir.name + ".tmp")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)
        self._snapshot(current, tmp_dir, self._latest_v_dir(id, prior_versions))
        os.rename(tmp_dir, v_dir)

        label = self._resolve_label(id, current, label_override, rec.get("label", ""))
        rec["label"] = label
        rec["versions"].append({
            "version": new_version,
            "date":    now_iso(),
            "code":    short_code(),
            "hashes":  new_hashes,
        })
        self._index[id] = rec
        self._save_index()          # the vN/ is renamed into place: register it at once
        _log.info("input/%s/%s: bumped to v%d (label=%r)", self.kind, id, new_version, label)

    def _current_hashes(self, id: str) -> dict[str, str]:
        current = self.root / id / "current"
        return _hash_files(current, self._load_bearing_files(id, current))

    @staticmethod
    def _privatise_current(current: Path) -> int:
        """Give every file under *current* its own inode; return how many
        were shared (link count > 1) and replaced by a private copy."""
        n = 0
        for child in current.rglob("*"):
            if child.is_file() and os.stat(child).st_nlink > 1:
                tmp = child.with_name(child.name + ".private~")
                shutil.copy2(child, tmp)
                os.replace(tmp, child)
                n += 1
        return n

    def _snapshot(
        self,
        src: Path,
        dst: Path,
        prior_version_dir: Optional[Path],
    ) -> None:
        """Copy every file under *src* into *dst*, hardlinking files whose
        content matches the prior version (if present)."""
        for child in src.rglob("*"):
            if not child.is_file():
                continue
            rel = child.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)

            linked = False
            if prior_version_dir is not None:
                prior_file = prior_version_dir / rel
                if prior_file.is_file() and sha256_file(prior_file) == sha256_file(child):
                    try:
                        os.link(prior_file, target)
                        linked = True
                    except OSError:
                        linked = False
            if not linked:
                shutil.copy2(child, target)

    def _latest_v_dir(self, id: str, prior_versions: list[dict]) -> Optional[Path]:
        if not prior_versions:
            return None
        v = prior_versions[-1]["version"]
        p = self.root / id / f"v{v}"
        return p if p.is_dir() else None

    def _load_bearing_files(self, id: str, current: Path) -> list[str]:
        if self.kind == "feed":
            declared = self._feed_load_bearing.get(id)
            if declared:
                return list(declared)
            if not current.is_dir():
                return []
            return sorted(
                p.name for p in current.iterdir()
                if p.is_file() and not p.name.lower().endswith(_FEED_IGNORE_SUFFIXES)
            )
        names = list(_DEFAULT_LOAD_BEARING[self.kind])
        if self.kind == "params" and (current / PARAMS_PARENTS).is_file():
            names.append(PARAMS_PARENTS)
        if self.kind == "acc" and (current / ACC_SPEC).is_file():
            names.append(ACC_SPEC)
        return names

    def _resolve_label(
        self,
        id: str,
        current: Path,
        override: Optional[str],
        carry_forward: str,
    ) -> str:
        if override:
            return override
        if self.kind == "feed":
            label = self._feed_meta_label(current)
            if label:
                return label
        if carry_forward:
            return carry_forward
        return id

    @staticmethod
    def _feed_meta_label(current: Path) -> Optional[str]:
        if not current.is_dir():
            return None
        # meta.xlsx is the metadata workbook a feed run reads; conc.xlsx holds the maps
        for p in sorted(current.iterdir(), key=lambda q: (q.name != "meta.xlsx", q.name)):
            if p.suffix.lower() == ".xlsx":
                try:
                    meta = DataFeedMetadata.from_excel(str(p))
                    name = getattr(meta, "feed_name", "") or ""
                    return name.strip() or None
                except Exception as exc:
                    _log.warning("input/feed: no label from %s (%s: %s)", p,
                                 type(exc).__name__, exc)
                    return None
        return None

    # ── internal: index IO + lookups ──────────────────────────────────

    def _load_index(self) -> None:
        if self._index_path.is_file():
            with open(self._index_path, encoding="utf-8") as f:
                self._index = json.load(f)

    def _save_index(self) -> None:
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._index_path.with_name(self._index_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._index, f, indent=2, sort_keys=True)
        os.replace(tmp, self._index_path)       # a crash mid-write keeps the old index

    def _require_entry(self, id: str) -> dict:
        if id not in self._index:
            raise KeyError(
                f"input/{self.kind}: no id {id!r} registered. "
                f"Add files under data/input/{self.kind}/{id}/current/ and call initialize()."
            )
        return self._index[id]

    def _require_version(self, id: str, version: int) -> dict:
        for v in self._index[id]["versions"]:
            if v["version"] == version:
                return v
        raise KeyError(f"input/{self.kind}/{id}: version {version} not registered")

    def _effective_version(
        self,
        id: str,
        explicit: int | None,
        rec: dict,
    ) -> int:
        if explicit is not None:
            return explicit
        if id in self._pins:
            return self._pins[id]
        return rec["versions"][-1]["version"]


def pins_from_inputs(inputs: dict) -> dict[str, dict[str, int]]:
    """Pin every input version that a run's sidecar records in ``parents.inputs``.

    The pins replay the run's inputs through :meth:`InputRegistries.initialize`.

    Parameters
    ----------
    inputs : dict
        ``parents.inputs`` of a sidecar: one entry, or a list of entries, per kind.

    Returns
    -------
    dict of str to dict of str to int
        ``{kind: {id: version}}``.

    Raises
    ------
    ValueError
        If the inputs name an unknown kind.
    """
    pins: dict[str, dict[str, int]] = {}
    for kind, refs in inputs.items():
        if kind not in _KINDS:
            raise ValueError(f"parents.inputs: unknown input kind {kind!r}; expected one "
                             f"of {_KINDS}")
        for ref in ([refs] if isinstance(refs, dict) else refs):
            pins.setdefault(kind, {})[ref["id"]] = ref["version"]
    return pins


def input_pins(imp_sidecar: dict, acc_id: str) -> dict[str, dict[str, int]]:
    """Return the pins that replay every input version a Stage-2 sidecar records.

    Parameters
    ----------
    imp_sidecar : dict
        The ``metadata.json`` payload of a Stage-2 run.
    acc_id : str
        The accounting structure id of the run that replays; the pinned run must
        have been built on it.

    Returns
    -------
    dict of str to dict of str to int
        ``{kind: {id: version}}``.

    Raises
    ------
    ValueError
        If the pinned run was built on another accounting structure.
    """
    pins   = pins_from_inputs(imp_sidecar["parents"]["inputs"])
    run_id = imp_sidecar["run_id"]
    if acc_id not in pins.get("acc", {}):
        raise ValueError(f"--pin-inputs-from {run_id}: {run_id} was built on acc "
                         f"{sorted(pins.get('acc', {}))}, this run on {acc_id!r}")
    return pins


# ──────────────────────────────────────────────────────────────────────
# Convenience wrapper across the kinds
# ──────────────────────────────────────────────────────────────────────

@dataclass
class InputRegistries:
    """The four input registries, one per kind.

    Parameters
    ----------
    feed : InputRegistry
        The ``feed`` registry.
    acc : InputRegistry
        The ``acc`` registry.
    params : InputRegistry
        The ``params`` registry.
    mask : InputRegistry
        The ``mask`` registry.
    """

    feed:   InputRegistry
    acc:    InputRegistry
    params: InputRegistry
    mask:   InputRegistry

    @classmethod
    def initialize(
        cls,
        root: Path | str = Path("data/input"),
        label_overrides: dict[str, dict[str, str]] | None = None,
        pins: dict[str, dict[str, int]] | None = None,
        feed_load_bearing: dict[str, list[str]] | None = None,
    ) -> "InputRegistries":
        """Register the current inputs of every kind and return the four registries.

        Parameters
        ----------
        root : pathlib.Path or str, default "data/input"
            The directory that holds the kind subtrees.
        label_overrides : dict of str to dict of str to str, optional
            A label by id, per kind.
        pins : dict of str to dict of str to int, optional
            A version by id, per kind.
        feed_load_bearing : dict of str to list of str, optional
            The load-bearing files of each feed id.

        Returns
        -------
        InputRegistries
            The registries, each initialised.
        """
        label_overrides = label_overrides or {}
        pins = pins or {}
        return cls(
            feed=InputRegistry("feed", root, feed_load_bearing=feed_load_bearing).initialize(
                label_overrides.get("feed"), pins.get("feed")),
            acc=InputRegistry("acc", root).initialize(
                label_overrides.get("acc"), pins.get("acc")),
            params=InputRegistry("params", root).initialize(
                label_overrides.get("params"), pins.get("params")),
            mask=InputRegistry("mask", root).initialize(
                label_overrides.get("mask"), pins.get("mask")),
        )

    @classmethod
    def load(cls, root: Path | str = Path("data/input")) -> "InputRegistries":
        """Open the registries as a read-only view.

        The view resolves against what is registered and never versions a
        ``current/``. Use it for lookups and diagnostics; a pipeline step registers its
        inputs with :meth:`initialize`.

        Parameters
        ----------
        root : pathlib.Path or str, default "data/input"
            The directory that holds the kind subtrees.

        Returns
        -------
        InputRegistries
            The registries, not initialised.
        """
        return cls(
            feed=InputRegistry("feed", root),
            acc=InputRegistry("acc", root),
            params=InputRegistry("params", root),
            mask=InputRegistry("mask", root),
        )
