"""_platform.py
==============
The one place that asks which runtime pySUTO runs in.

``IN_BROWSER`` is true on Pyodide (platform ``emscripten``), where Python starts no
thread, ``to_parquet(path)`` leaves a file of 0 bytes on JupyterLite's drive, and no child
process can start. ``THREADS_AVAILABLE`` is derived from it. Both are module attributes so
that a test sets them.
"""
from __future__ import annotations

import sys

IN_BROWSER:        bool = sys.platform == "emscripten"
THREADS_AVAILABLE: bool = not IN_BROWSER
