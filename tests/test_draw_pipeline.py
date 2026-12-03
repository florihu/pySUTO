"""test_draw_pipeline.py — ``tools/draw_pipeline.py`` redraws the tutorial's pipeline
figure (#205); the shipped SVG is its output, byte for byte, and it needs no network."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import draw_pipeline  # noqa: E402

from pysuto.tutorial import PACKAGE_DIR  # noqa: E402


def test_the_shipped_svg_is_what_the_script_draws():
    shipped = (PACKAGE_DIR / "pipeline.svg").read_text(encoding="utf-8")
    assert shipped == draw_pipeline.draw()


def test_the_figure_names_the_six_stages_and_loads_nothing_from_outside():
    svg = draw_pipeline.draw()
    for word in ("feeds", "prior", "rows", "QP", "posterior", "PSUT"):
        assert word in svg
    assert not re.search(r"(href|src)=|url\((?!#)|@import|<script", svg)
