"""icsg_feed.py
============
Build the ICSG copper-flow feed: a thin driver over ``copper_stage1.drive``.

The feed's policy is the copper case's complete ``ICSG_SPEC`` in ``scripts/copper_feed.py``: the loaders, the concordance tables, the BACI-trade-share weights (#53 refuses stale ones) and the observed zeros; the acc id is ``config/config.yaml``'s ``pipeline.acc_id``.
The step's place in the Stage 1 build order, its guard and its ``--help`` text are its row
of ``STEPS`` in ``scripts/copper_stage1.py`` (the table is in ``scripts/README.md``). Run it
from the repo root, once the inputs it reads are registered. ``python -m pysuto run`` runs
it through copper's Stage 1 hook, which holds the stage lock itself.

Reads
-----
``data/input/feed/icsg/v<N>/`` at the registered version in force: ``values.csv`` (the
cleaned yearbook flows of icsg_clean.py), ``conc.xlsx`` (the concordance workbook) and
``meta.xlsx`` (the pedigree sidecar); ``data/input/params/trade_shares/`` (the fan weights
of build_trade_shares.py); ``data/proc/acc/<acc_id>/`` (the accounting structure).

Writes
------
``data/proc/feed/registry/<run_id>/`` with ``feed.pkl`` (the weight matrix and the
concordance), ``result.npz`` (F_root, sigma_root, cv_root, cv_src and observed_zero) and
``metadata.json`` (the sidecar, whose ``parents`` record the input versions);
``data/proc/feed/registry/registry.json`` indexes the runs. Its log is
``data/logs/icsg_<timestamp>.log``. Takes ``data/proc/.stage.lock`` (#101).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from copper_feed import ICSG_SPEC
from copper_stage1 import drive

if __name__ == "__main__":
    drive(ICSG_SPEC)
