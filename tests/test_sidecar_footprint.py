"""test_sidecar_footprint.py
============================
The footprint of a stage in its sidecar where the runtime has no ``getrusage``: Pyodide
ships a ``resource`` module without it, and the stage must still write its sidecar.
"""
from __future__ import annotations

import types

from pysuto.registry import _sidecar


def test_a_resource_module_without_getrusage_leaves_the_peak_memory_unknown(monkeypatch):
    monkeypatch.setattr(_sidecar, "resource", types.ModuleType("resource"))
    assert _sidecar._footprint()["peak_rss_mb"] is None


def test_no_resource_module_leaves_the_peak_memory_unknown(monkeypatch):
    monkeypatch.setattr(_sidecar, "resource", None)
    assert _sidecar._footprint()["peak_rss_mb"] is None
