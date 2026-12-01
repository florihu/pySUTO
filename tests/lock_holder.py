"""lock_holder.py
================
A test helper: hold the stage lock of a ``proc`` directory from another thread.

``stage_lock`` is re-entrant for the thread that holds it, so a test that needs a
second driver, one that does not hold the lock, takes the lock in a thread of its own and
releases it on exit. A test of a process boundary starts a real process instead.
"""
from __future__ import annotations

import contextlib
import threading

from pysuto.registry import stage_lock


@contextlib.contextmanager
def held_by_another_thread(root: str, driver: str = "held_by_test"):
    """Hold ``<root>/.stage.lock`` as *driver* in a thread of its own for the block."""
    taken, release = threading.Event(), threading.Event()

    def hold():
        with stage_lock(driver, root=str(root)):
            taken.set()
            release.wait()

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        if not taken.wait(timeout=10):
            raise RuntimeError(f"the thread did not take the lock of {root}")
        yield
    finally:
        release.set()
        thread.join()
