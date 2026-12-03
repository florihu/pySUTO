"""
lock.py
=======
The advisory lock every stage driver takes on ``data/proc`` (#101).

The output registries have no locking of their own: two drivers writing one checkout
lose index entries, and a lost const entry orphans its 0.85 GB run directory. A driver
wraps its ``main()`` in :func:`stage_lock`; a stage function wears :func:`stage_locked`,
so the lock is part of its interface. A second driver started meanwhile fails fast with
:class:`LockHeld`, naming the holder. The thread that holds the lock enters it again
without refusal, so a chain in one process and a stage that calls another nest. A lock
left behind by a process that no longer exists is stale and taken over with a warning. A
lock file that names no holder is a driver between creating and writing it, so it counts
as held; one left empty by a crash in that instant has to be removed by hand.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import inspect
import json
import os
import threading
import time
from typing import Callable, Iterator

from pysuto._provenance import now_iso
from pysuto.logging import get_logger

_log = get_logger("pysuto.registry.lock")

LOCK_NAME = ".stage.lock"

# The holder of the lock exports its pid in this variable to the processes it starts (a
# stage function, through ``children_join``, to the feed hook's builder scripts); a
# :func:`stage_lock` there finds that pid in the lock file and joins the hold instead of
# refusing it.
HOLDER_ENV = "PYSUTO_STAGE_LOCK_PID"


class _Held(threading.local):
    """The lock files the calling thread holds (absolute paths): a nested
    :func:`stage_lock` on one of them is a re-entry, not a second driver. Another thread
    of the process holds nothing here and is still refused."""

    def __init__(self) -> None:
        self.paths: list = []


_held = _Held()


class LockHeld(RuntimeError):
    """Another live stage driver holds the lock on this ``data/proc``."""


_WINDOWS = os.name == "nt"
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_ERROR_ACCESS_DENIED = 5


def _kernel32():
    """The kernel32 handle with typed signatures (a test replaces this seam)."""
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    return k32


def _alive_windows(pid: int) -> bool:
    """Ask the OS whether *pid* runs, sending nothing: on Windows ``os.kill(pid, 0)``
    is a ``CTRL_C_EVENT``, a real signal to the holder's console group."""
    k32 = _kernel32()
    handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ctypes.get_last_error() == _ERROR_ACCESS_DENIED   # another user's process
    try:
        code = ctypes.c_ulong()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True                      # a process we opened but cannot query: live
        return code.value == _STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def _alive(pid: int) -> bool:
    if _WINDOWS:
        return _alive_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:          # another user's live process
        return True
    return True


def _open_new(path: str) -> int | None:
    """Create *path* exclusively and return its descriptor, or None if the name is taken.
    On Windows a file that another process is deleting refuses the create with
    ``PermissionError`` instead of ``FileExistsError``; its name is still taken."""
    try:
        return os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return None
    except PermissionError:
        if _WINDOWS:
            return None
        raise


# On Windows a file that another thread or process has open cannot be deleted (WinError
# 32), and every taker reads the lock file for an instant, so a removal retries.
_REMOVE_TRIES  = 200
_REMOVE_WAIT_S = 0.005


def _remove(path: str) -> None:
    """Remove *path* if it exists. On Windows, a file another reader holds open refuses
    the removal with ``PermissionError`` while the read lasts: retry for about a second,
    then raise. Elsewhere a ``PermissionError`` is raised at once."""
    for _ in range(_REMOVE_TRIES - 1):
        try:
            os.remove(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if not _WINDOWS:
                raise
            time.sleep(_REMOVE_WAIT_S)
    with contextlib.suppress(FileNotFoundError):
        os.remove(path)


def _create(path: str, driver: str) -> bool:
    fd = _open_new(path)
    if fd is None:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "driver": driver, "started_at": now_iso()}, f)
    return True


def _holder(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _take_over(path: str, dead_pid: int, driver: str) -> None:
    """Replace the stale lock of *dead_pid* by this driver's, for exactly one taker.

    Takers serialise on a guard file created with ``O_EXCL``; the one that holds it
    re-reads the lock and, only if it still names *dead_pid*, removes it and creates its
    own. A taker that lost the guard, or finds another holder in the lock, raises
    :class:`LockHeld` and removes nothing, so a fresh lock is never deleted (#279). A
    guard left by a crash inside these few lines has to be removed by hand."""
    guard = path + ".takeover"
    fd = _open_new(guard)
    if fd is None:
        raise LockHeld(f"{path} is being taken over by another driver (guard {guard}; "
                       f"if none is running, remove it by hand)")
    os.close(fd)
    try:
        held = _holder(path)
        if os.path.exists(path) and held.get("pid") != dead_pid:
            raise LockHeld(f"{path} was taken by {held.get('driver', '?')} (pid "
                           f"{held.get('pid', '?')}) while {driver} replaced a stale lock")
        _remove(path)
        if not _create(path, driver):
            raise LockHeld(f"{path} was taken by {_holder(path).get('driver', '?')} "
                           f"while {driver} replaced a stale lock")
    finally:
        _remove(guard)


@contextlib.contextmanager
def children_join(path: str) -> Iterator[None]:
    """Let the processes started inside the block join the hold of the lock at ``path``
    that this process owns, by exporting ``HOLDER_ENV`` for them; a hold this
    process only joined is left as the environment already names it.

    A stage step run by hand holds the lock itself, and the builder scripts its Stage 1
    hook starts take the lock in turn: without this they would be refused.

    Parameters
    ----------
    path : the lock file :func:`stage_lock` yields.
    """
    if _holder(path).get("pid") != os.getpid():
        yield
        return
    before = os.environ.get(HOLDER_ENV)
    os.environ[HOLDER_ENV] = str(os.getpid())
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(HOLDER_ENV, None)
        else:
            os.environ[HOLDER_ENV] = before


@contextlib.contextmanager
def stage_lock(driver: str, root: str = os.path.join("data", "proc")) -> Iterator[str]:
    """Hold ``<root>/.stage.lock`` for the duration of the block.

    A process that the holder started (``HOLDER_ENV`` names a pid that is not this
    process's) joins that hold: it neither takes nor removes the lock. So does a nested
    call in the thread that holds it, while the lock file still names this process. A
    lock removed or taken over underneath is no hold, and the call takes it afresh.

    Parameters
    ----------
    driver : str
        The driver's name, written into the lock for the refusal message.
    root : str, default "data/proc"
        The ``data/proc`` directory the driver writes; created if missing.

    Yields
    ------
    str
        The path of the lock file.

    Raises
    ------
    LockHeld
        Another thread or process holds the lock, or a lock file names no holder yet;
        the message names the driver, pid and start of the holder.
    """
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, LOCK_NAME)
    inherited = os.environ.get(HOLDER_ENV, "")
    if (inherited.isdigit() and int(inherited) != os.getpid()
            and _holder(path).get("pid") == int(inherited)):
        yield path                          # the process that started us holds it
        return
    key = os.path.abspath(path)
    stack = _held.paths
    if key in stack and _holder(path).get("pid") == os.getpid():
        yield path                          # this thread holds it: a nested call
        return
    if not _create(path, driver):
        held = _holder(path)
        pid = held.get("pid")
        if not isinstance(pid, int):
            raise LockHeld(f"{path} names no holder yet (a driver is writing it); if no "
                           f"driver is running, remove it by hand")
        if _alive(pid):
            raise LockHeld(
                f"{path} is held by {held.get('driver', '?')} (pid {pid}, since "
                f"{held.get('started_at', '?')}); registries have no locking, so stage "
                f"drivers run one at a time in a checkout")
        _log.warning("stale stage lock of %s (pid %s, since %s) taken over by %s",
                     held.get("driver", "?"), pid, held.get("started_at", "?"), driver)
        _take_over(path, pid, driver)
    stack.append(key)
    try:
        yield path
    finally:
        stack.remove(key)
        if _holder(path).get("pid") == os.getpid():
            _remove(path)


def stage_locked(driver: str, proc_of: Callable[[dict], str]):
    """Make a decorator that holds ``<proc>/.stage.lock`` for each call of a function.

    The lock is part of the function's interface: a notebook, a chain in one process and
    ``python -m pysuto <step>`` all get it. A second live process is refused with
    :class:`LockHeld` before the body runs, and so is another thread. The processes
    that the body starts join the hold through ``children_join``. A call nested in
    a holder of the same thread re-enters it.

    Parameters
    ----------
    driver : str
        The name written into the lock.
    proc_of : callable
        Maps the call's bound arguments (defaults applied, as a dictionary by name) to
        the ``data/proc`` directory that the function writes.

    Returns
    -------
    callable
        The decorator.
    """
    def decorate(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            with stage_lock(driver, root=proc_of(dict(bound.arguments))) as path, \
                    children_join(path):
                return fn(*args, **kwargs)
        return wrapper
    return decorate
