"""
_sidecar.py
===========
The public helpers behind the output registries:

* JSON IO (the numpy-aware :class:`NpEncoder`, :func:`json_dump`, :func:`json_load`).
* The compact run-id stamp; the timestamp and the short code live in ``_provenance``.
* Run-id minting (``make_run_id``).
* The trimmed top-level index row (:class:`RegistryEntry`).
* The per-run sidecar payload builder (:func:`build_sidecar`), with the
  ``environment`` and ``footprint`` blocks every sidecar carries and the
  :func:`stage_timer` that measures a stage's wall time.

Anything in here is reachable from ``pysuto.registry`` via the package
``__init__.py`` re-exports — call sites should keep using the flat path.
"""

from __future__ import annotations

import contextvars
import json
import os
import platform
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from importlib import metadata as importlib_metadata
from typing import Any, Iterator, Optional

import numpy as np

from pysuto._provenance import short_code

try:
    import resource
except ImportError:                      # Windows
    resource = None


# =============================================================================
# JSON helpers
# =============================================================================

class NpEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalars, arrays, and date objects.

    Numpy integers and floats become ``int`` and ``float``, arrays become lists and
    dates and datetimes become ISO strings.

    Parameters
    ----------
    skipkeys : bool, default False
        Skip a key that is not a basic type instead of raising.
    ensure_ascii : bool, default True
        Escape every non-ASCII character in the output.
    check_circular : bool, default True
        Detect a circular reference and raise.
    allow_nan : bool, default True
        Write ``NaN`` and infinity as their JavaScript literals.
    sort_keys : bool, default False
        Sort the keys of a dictionary.
    indent : int or str, optional
        Indent width of the output; ``None`` writes one line.
    separators : tuple of str, optional
        The item and key separators of the output.
    default : callable, optional
        A function that serialises an object this encoder does not handle.
    """

    def default(self, obj: Any) -> Any:
        """Return a JSON-serialisable form of a numpy or date value.

        Parameters
        ----------
        obj : object
            The value; numpy scalars and arrays and dates are converted.

        Returns
        -------
        object
            The converted value.

        Raises
        ------
        TypeError
            If the value has no JSON form.
        """
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        return super().default(obj)


def json_dump(obj: Any, path: str) -> None:
    """Write an object as JSON through a temp file and ``os.replace``.

    A crash mid-write leaves the previous file whole. The parent directory is created
    if missing and numpy values are encoded by :class:`NpEncoder`.

    Parameters
    ----------
    obj : object
        The JSON-serialisable object to write.
    path : str
        The file to write.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, cls=NpEncoder)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def json_load(path: str) -> Any:
    """Read a JSON file.

    Parameters
    ----------
    path : str
        The file.

    Returns
    -------
    object
        The decoded content.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _ts_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def make_run_id(stage: str) -> str:
    """Mint a run id of the form ``{stage}_{YYYYMMDD_HHMMSS}_{8hex}``.

    Parameters
    ----------
    stage : str
        The stage prefix of the id, for example ``"opt"`` or ``"feed_<feed_id>"``.

    Returns
    -------
    str
        The run id: the prefix, the UTC time stamp and a short random code.
    """
    return f"{stage}_{_ts_compact()}_{short_code()}"


# =============================================================================
# Trimmed index entry
# =============================================================================

@dataclass
class RegistryEntry:
    """One row in the top-level ``registry.json`` (four fields on disk).

    On load, ``run_dir`` is filled in from ``{storage_dir}/{run_id}`` as a convenience
    for callers; it is not persisted.

    Parameters
    ----------
    run_id : str
        The run id.
    stage : str
        The stage name of the registry that holds the run.
    label : str
        The human label of the run.
    created_at : str
        The creation time as an ISO string.
    run_dir : str, default ""
        The run directory; empty until the registry fills it in.
    """

    run_id:     str
    stage:      str
    label:      str
    created_at: str
    run_dir:    str = ""

    INDEX_FIELDS = ("run_id", "stage", "label", "created_at")

    def to_index_dict(self) -> dict:
        """Return the four persisted fields as a dictionary.

        Returns
        -------
        dict
            ``run_id``, ``stage``, ``label`` and ``created_at``; ``run_dir`` is left out.
        """
        return {k: getattr(self, k) for k in self.INDEX_FIELDS}

    @classmethod
    def from_index_dict(cls, d: dict, *, storage_dir: str = "") -> "RegistryEntry":
        """Build an entry from one row of ``registry.json``.

        Parameters
        ----------
        d : dict
            The row; ``label`` may be absent.
        storage_dir : str, default ""
            The registry's storage directory; when given, ``run_dir`` is set to
            ``{storage_dir}/{run_id}``.

        Returns
        -------
        RegistryEntry
            The entry.
        """
        return cls(
            run_id     = d["run_id"],
            stage      = d["stage"],
            label      = d.get("label", ""),
            created_at = d["created_at"],
            run_dir    = os.path.join(storage_dir, d["run_id"]) if storage_dir else "",
        )


# =============================================================================
# Provenance blocks (#210)
# =============================================================================

ENVIRONMENT_PACKAGES = ("numpy", "scipy", "pandas", "pyarrow", "clarabel")
_GIT_TIMEOUT_S       = 10.0

_stage_start: contextvars.ContextVar = contextvars.ContextVar(
    "pysuto_stage_start", default=None)
_environment_cache: Optional[dict] = None


@contextmanager
def stage_timer() -> Iterator[None]:
    """Mark the start of a stage: a sidecar built inside reads its wall time.

    Usable as a context manager or, with the call parentheses, as a decorator
    (``@stage_timer()``). Nested timers restore the outer start on exit."""
    token = _stage_start.set(time.perf_counter())
    try:
        yield
    finally:
        _stage_start.reset(token)


def _git(*args: str) -> Optional[str]:
    """Stdout of ``git <args>`` run in the pysuto package directory; ``None`` when git is
    absent, times out or fails (no git metadata)."""
    try:
        out = subprocess.run(
            ["git", *args], cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, timeout=_GIT_TIMEOUT_S, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _environment() -> dict:
    """What produced a run: the code, Python and the numerical stack. Computed once per
    process (one pair of git calls); a copy is returned."""
    global _environment_cache
    if _environment_cache is None:
        commit = _git("rev-parse", "HEAD")
        dirty  = None
        if commit is not None:
            status = _git("status", "--porcelain", "--untracked-files=no")
            dirty  = None if status is None else bool(status)
        _environment_cache = {
            "pysuto_version": _package_version("pysuto"),
            "git_commit":     commit,
            "git_dirty":      dirty,
            "python":         platform.python_version(),
            **{name: _package_version(name) for name in ENVIRONMENT_PACKAGES},
        }
    return dict(_environment_cache)


def _footprint() -> dict:
    """The stage's wall time (``None`` outside a :func:`stage_timer`) and the process's
    peak resident memory so far, MB (``None`` where ``resource`` is unavailable)."""
    start = _stage_start.get()
    peak  = None
    if getattr(resource, "getrusage", None) is not None:   # Pyodide's has none
        rss  = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = rss / 2**20 if sys.platform == "darwin" else rss / 2**10   # bytes / KB
    return {"wall_s":      None if start is None else time.perf_counter() - start,
            "peak_rss_mb": peak}


# =============================================================================
# Sidecar schema helper
# =============================================================================

def build_sidecar(
    *,
    run_id:        str,
    stage:         str,
    label:         str,
    created_at:    str,
    parents:       dict,
    stage_config:  Optional[dict] = None,
    stage_summary: Optional[dict] = None,
    extra:         Optional[dict] = None,
) -> dict:
    """Assemble the per-run sidecar payload.

    Every sidecar carries an ``environment`` block (code version and commit, Python,
    the numerical stack) and a ``footprint`` block (the stage's wall time and the
    process's peak resident memory). Both live outside ``parents``.

    Parameters
    ----------
    run_id : str
        The run id.
    stage : str
        The stage name.
    label : str
        The human label of the run.
    created_at : str
        The creation time as an ISO string.
    parents : dict
        ``{"inputs": {...}, "upstream": {...}}``; either sub-dictionary may be empty
        or absent.
    stage_config : dict, optional
        The knobs and settings the stage ran with.
    stage_summary : dict, optional
        The stage's result summary.
    extra : dict, optional
        Further top-level fields that a stage stores, merged into the payload.

    Returns
    -------
    dict
        The sidecar payload, ready for ``json_dump``.
    """
    payload = {
        "run_id":        run_id,
        "stage":         stage,
        "label":         label,
        "created_at":    created_at,
        "parents":       {
            "inputs":   parents.get("inputs",   {}),
            "upstream": parents.get("upstream", {}),
        },
        "stage_config":  stage_config  or {},
        "stage_summary": stage_summary or {},
        "environment":   _environment(),
        "footprint":     _footprint(),
    }
    if extra:
        payload.update(extra)
    return payload
