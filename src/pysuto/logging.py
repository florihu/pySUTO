"""
logging.py
==========
Named loggers with a console handler, and the per-module and per-run log files a driver
turns on (:func:`configure_file_logs`, :func:`start_run_log`, :func:`add_run_handler`).
Importing this module writes nothing. Imports nothing from pysuto.
"""

from __future__ import annotations

import logging
import sys
import os
import threading
from datetime import datetime


_LOG_DIR = None          # set by configure_file_logs(); None until a run asks for files
_NAMES: list = []        # every logger get_logger returned, in first-call order
_LOCK = threading.Lock() # guards _LOG_DIR, _NAMES and the file-handler swap (threads)


class _ConsoleHandler(logging.StreamHandler):
    """A stream handler that replaces a character its stream cannot encode.

    A pipe on Windows encodes with the ANSI code page (cp1252), which lacks ``≈`` and ``→``;
    the plain handler then drops the whole record with a "Logging error".
    """

    def format(self, record):
        text = super().format(record)
        enc = getattr(self.stream, "encoding", None)
        return text.encode(enc, "replace").decode(enc) if enc else text


def utf8_stdio_env(env=None) -> dict:
    """Return an environment in which a child Python writes UTF-8 to stdout and stderr.

    ``PYTHONIOENCODING`` sets the streams only; ``PYTHONUTF8`` would also change the
    default encoding of every ``open()`` of the child, which the pipeline does not want.

    Parameters
    ----------
    env : mapping of str to str, optional
        The environment to copy; this process's environment if omitted.

    Returns
    -------
    dict
        A copy of ``env`` with the stream encoding set, whatever the locale.
    """
    out = dict(os.environ if env is None else env)
    out["PYTHONIOENCODING"] = "utf-8"
    return out


def use_utf8_stdio() -> None:
    """Make this process's stdout and stderr UTF-8, for a driver run directly with
    redirected output: a pipe or file on Windows encodes with cp1252, which lacks the
    ``σ`` and ``→`` of the diag summaries. A stream without ``reconfigure`` is left."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and getattr(stream, "encoding", "") != "utf-8":
            stream.reconfigure(encoding="utf-8")


def get_logger(name="system"):
    """
    Return a named logger with a console handler and no file handler.

    Importing pySUTO writes nothing to disk; the per-module file
    ``<log_dir>/<name>.log`` appears only after :func:`configure_file_logs` names a
    directory. Calling get_logger with the same name twice is idempotent
    (handlers are not duplicated).

    Parameters
    ----------
    name : str, default "system"
        The logger name; also the stem of its per-module log file.

    Returns
    -------
    logging.Logger
        The logger of that name.
    """
    logger = logging.getLogger(name)
    with _LOCK:
        if not logger.handlers:  # no duplicate handlers; own ones only
            logger.setLevel(logging.DEBUG)
            ch = _ConsoleHandler(sys.stdout)
            ch.setFormatter(_formatter())
            logger.addHandler(ch)
            _NAMES.append(name)
            if _LOG_DIR is not None:
                _add_file_handler(logger, name)

    return logger


def configure_file_logs(log_dir) -> None:
    """
    Send the per-module logs to ``<log_dir>/<name>.log`` from now on.

    Adds a file handler to every logger :func:`get_logger` has returned and to
    every one it returns later. A driver calls it once with ``<data-dir>/logs``;
    the directory is created here, not at import. Calling it again with the same
    directory is a no-op; with another one, the loggers move to the new directory.

    Parameters
    ----------
    log_dir : str or path-like
        Directory of the per-module log files; created if absent.
    """
    global _LOG_DIR
    log_dir = os.fspath(log_dir)
    with _LOCK:
        if log_dir == _LOG_DIR:
            return
        _LOG_DIR = log_dir
        os.makedirs(log_dir, exist_ok=True)
        for name in _NAMES:
            logger = logging.getLogger(name)
            for h in [h for h in logger.handlers if isinstance(h, logging.FileHandler)]:
                logger.removeHandler(h)
                h.close()
            _add_file_handler(logger, name)


def start_run_log(data_dir, name: str) -> str:
    """
    Start the logs of one driver run under ``<data_dir>/logs`` and return that directory.

    Makes stdout and stderr UTF-8 (``use_utf8_stdio``), calls
    :func:`configure_file_logs` for the per-module files and attaches the timestamped run
    handler ``<data_dir>/logs/<name>_<YYYYmmdd_HHMMSS>.log`` to the root logger
    (:func:`add_run_handler`).

    Parameters
    ----------
    data_dir : str or path-like
        The data directory; the logs go under its ``logs`` folder.
    name : str
        Stem of the timestamped run log file.

    Returns
    -------
    str
        The log directory ``<data_dir>/logs``.
    """
    use_utf8_stdio()
    log_dir = os.path.join(os.fspath(data_dir), "logs")
    configure_file_logs(log_dir)
    add_run_handler(os.path.join(log_dir, f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log"))
    return log_dir


def _add_file_handler(logger: logging.Logger, name: str) -> None:
    fh = logging.FileHandler(os.path.join(_LOG_DIR, f"{name}.log"), encoding="utf-8")
    fh.setFormatter(_formatter())
    logger.addHandler(fh)


def add_run_handler(log_path: str) -> logging.FileHandler:
    """
    Attach a file handler for this run to the root logger.

    Because all named loggers propagate to root by default, a single call
    here funnels every logger in the process into one file, without
    changing the per-module log files.

    Parameters
    ----------
    log_path : str
        Path of the log file; its folder is created if absent.

    Returns
    -------
    logging.FileHandler
        The handler, so the caller can remove it later.

    Examples
    --------
    >>> stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    >>> add_run_handler(f"{data_dir}/logs/run_{stamp}.log")  # doctest: +SKIP
    """
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(_formatter())
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(fh)
    return fh


def _formatter() -> logging.Formatter:
    return logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
    )
