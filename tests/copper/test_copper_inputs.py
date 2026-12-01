"""
test_copper_inputs.py
=====================
The raw-ICSG readers of the copper case, ``scripts/copper_inputs.py``: intake and
production by the recipes of ADR 0021 and 0027, read from the registered ICSG rows alone.
"""
from __future__ import annotations

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import pytest

import copper_case  # noqa: F401  (puts scripts/ on sys.path, #189)
import copper_inputs                              # noqa: E402
from copper_inputs import icsg_intake_production  # noqa: E402
from copper_labels import LABELS                  # noqa: E402


class _Inputs:
    """The slice of ``InputRegistries`` the raw-ICSG readers use: the ICSG feed's
    directory (values and region map)."""

    def __init__(self, feed_dir):
        self.feed = self
        self._dir = feed_dir

    def resolve(self, _id):
        return self._dir


def test_icsg_intake_and_production_follow_the_recipes_on_a_ten_row_fixture(
        tmp_path, monkeypatch):
    """ICSG intake U and production P per netted sector, from the raw rows alone, by
    ``production_recipes`` (ADR 0021, 0027): a region the region map lacks is dropped."""
    rows = [("Mining", "Concentrate", "Supply", "Chile", 100.0),
            ("Smelting", "Concentrate", "Use", "Chile", 80.0),
            ("Smelting", "Scrap", "Use", "Chile", 20.0),
            ("Refining", "Anode", "Use", "Chile", 90.0),
            ("Refining", "Scrap", "Use", "Chile", 10.0),
            ("SXEW", "Cathode", "Supply", "Chile", 30.0),
            ("Semi", "Cathode", "Use", "Chile", 60.0),
            ("USC", "Cathode", "Use", "Chile", 5.0),
            ("MESC", "Cathode", "Use", "Chile", 5.0),
            ("Mining", "Concentrate", "Supply", "Atlantis", 999.0)]
    pd.DataFrame(rows, columns=["Process", "Type", "Supply_Use", "Region", "Value"]
                 ).assign(Year=2018).to_csv(tmp_path / "values.csv", index=False)
    pd.DataFrame({"src_region": ["Chile"], "root_region": ["Chile"]}).to_excel(
        tmp_path / "conc.xlsx", sheet_name="region_map", index=False)
    monkeypatch.setattr(copper_inputs, "eff_nominals",
                        lambda inputs: {"Smelting": 0.5, "CFR": 0.8, "ER": 0.5})

    intake, production, reported = icsg_intake_production(_Inputs(tmp_path))

    # matte P = (80 + 20) * 0.5; anode P = (matte P + 10) * 0.8; cathode P = 90 * 0.5 + 30
    assert production == pytest.approx({("Concentrate", "Chile", "2018"): 100.0,
                                        ("Matte", "Chile", "2018"): 50.0,
                                        ("Anode", "Chile", "2018"): 48.0,
                                        ("Cathode", "Chile", "2018"): 75.0},
                                       rel=1e-12)
    # matte U = max(P_matte, anode use / eff_CFR - scrap into CFR) = max(50, 102.5)
    assert intake == pytest.approx({("Concentrate", "Chile", "2018"): 80.0,
                                    ("Matte", "Chile", "2018"): 102.5,
                                    ("Anode", "Chile", "2018"): 90.0,
                                    ("Cathode", "Chile", "2018"): 70.0},
                                   rel=1e-12)
    assert reported == {(s, "Chile") for s in LABELS.netted_sectors}
