"""
layout.py
=========
:class:`DataLayout`, the directory tree under a ``data_dir``, written once. A leaf: it
imports nothing from ``pysuto``, so the data layer (:mod:`pysuto.psut`) and the stages
(:mod:`pysuto.stages`, :mod:`pysuto.steps`) join their paths in the one place.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DataLayout:
    """The directory tree under a data directory.

    ``proc/<stage>/`` holds the run stores, ``input/`` the registries and ``logs/`` the
    logs. Paths are not knobs (ADR 0045): every stage takes the data directory and
    derives its paths here.

    Parameters
    ----------
    data_dir : str
        The root of the tree.
    """
    data_dir: str

    @property
    def proc(self) -> str:
        """The run stores: ``<data_dir>/proc``."""
        return os.path.join(self.data_dir, "proc")

    @property
    def input(self) -> str:
        """The input registries: ``<data_dir>/input``."""
        return os.path.join(self.data_dir, "input")

    @property
    def logs(self) -> str:
        """The logs: ``<data_dir>/logs``."""
        return os.path.join(self.data_dir, "logs")

    @property
    def feed_registry(self) -> str:
        """The registry of the feed runs: ``<data_dir>/proc/feed/registry``."""
        return os.path.join(self.proc, "feed", "registry")

    def stage_dir(self, stage: str) -> str:
        """Return the run store of a stage.

        Parameters
        ----------
        stage : str
            The stage name; ``acc`` is also valid.

        Returns
        -------
        str
            ``<data_dir>/proc/<stage>``.
        """
        return os.path.join(self.proc, stage)
