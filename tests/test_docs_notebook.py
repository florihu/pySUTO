"""test_docs_notebook.py
=======================
``tools/docs_notebook.py`` and the configuration of the tutorial pages of the
documentation site (``docs/site/conf.py``): the chapters are pages with their stored
outputs, the Plotly figure draws from the site's own ``plotly.min.js``, and the build
never runs a notebook. None of it needs Sphinx.
"""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import docs_notebook as N  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = ROOT / "src" / "pysuto" / "tutorial"
CONF = ROOT / "docs" / "site" / "conf.py"


def _conf_values() -> dict:
    """The top-level ``name = literal`` assignments of conf.py, read without running."""
    found = {}
    for node in ast.parse(CONF.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return found


class TestChapters:
    def test_the_eleven_chapters_are_numbered_without_a_gap(self):
        names = N.tutorial_chapters(TUTORIAL)
        assert len(names) == 11
        assert names[0] == "00_world.ipynb" and names[-1] == "10_your_case.ipynb"

    def test_a_gap_raises(self, tmp_path):
        for name in ("00_a.ipynb", "02_c.ipynb"):
            (tmp_path / name).write_text("{}")
        with pytest.raises(ValueError, match="gap"):
            N.tutorial_chapters(tmp_path)


class TestPlotly:
    FIG = {"data": [{"type": "sankey"}], "layout": {"title": "a </script> b"}}

    def _nb(self, data):
        return {"cells": [{"outputs": [{"data": data}]}]}

    def test_a_plotly_output_gets_html_that_calls_newplot(self):
        nb = self._nb({N.PLOTLY_MIME: self.FIG})
        assert N.plotly_to_html(nb) == 1
        html = nb["cells"][0]["outputs"][0]["data"]["text/html"]
        assert 'id="plotly-0-0"' in html and "Plotly.newPlot" in html

    def test_the_figure_cannot_close_the_script_tag(self):
        nb = self._nb({N.PLOTLY_MIME: self.FIG})
        N.plotly_to_html(nb)
        html = nb["cells"][0]["outputs"][0]["data"]["text/html"]
        assert html.count("</script>") == 1

    def test_the_html_embeds_the_figure_unchanged(self):
        nb = self._nb({N.PLOTLY_MIME: self.FIG})
        N.plotly_to_html(nb)
        html = nb["cells"][0]["outputs"][0]["data"]["text/html"]
        payload = html.split("var fig = ", 1)[1].split("; Plotly", 1)[0]
        assert json.loads(payload.replace("<\\/", "</")) == self.FIG

    def test_the_plotly_type_is_gone_because_myst_nb_warns_on_it(self):
        nb = self._nb({N.PLOTLY_MIME: self.FIG})
        N.plotly_to_html(nb)
        assert N.PLOTLY_MIME not in nb["cells"][0]["outputs"][0]["data"]

    def test_an_output_with_html_already_keeps_it(self):
        nb = self._nb({N.PLOTLY_MIME: self.FIG, "text/html": "<b>x</b>"})
        assert N.plotly_to_html(nb) == 1
        assert nb["cells"][0]["outputs"][0]["data"] == {"text/html": "<b>x</b>"}

    def test_the_notebook_file_is_not_changed(self):
        path = TUTORIAL / "06_psut_piot.ipynb"
        before = path.read_bytes()
        nb = json.loads(before)
        assert N.plotly_to_html(nb) == 1          # chapter 06 holds the one Sankey
        assert path.read_bytes() == before

    def test_no_other_chapter_holds_a_plotly_only_output(self):
        figures = {"00_": 1, "06_": 1}     # the structure of chapter 00, the Sankey of 06
        for name in N.tutorial_chapters(TUTORIAL):
            nb = json.loads((TUTORIAL / name).read_text(encoding="utf-8"))
            assert N.plotly_to_html(nb) == figures.get(name[:3], 0), name


class TestNoExecution:
    def test_the_configuration_never_lets_myst_nb_run_a_notebook(self):
        assert _conf_values().get("nb_execution_mode") == "off"

    def test_no_chapter_asks_for_an_execution_in_its_metadata(self):
        for name in N.tutorial_chapters(TUTORIAL):
            meta = json.loads((TUTORIAL / name).read_text(encoding="utf-8"))["metadata"]
            assert "mystnb" not in meta and "execution" not in meta, name

    def test_the_reader_is_the_one_that_does_not_run(self):
        assert _conf_values().get("nb_custom_formats") == {
            ".ipynb": ["docs_notebook.read_notebook", {}]}


class TestHooks:
    def test_the_toctree_lists_the_chapters_in_order_without_their_suffix(self):
        text = N.tutorial_toctree(["00_a.ipynb", "01_b.ipynb"])
        assert "```{toctree}" in text and text.index("00_a") < text.index("01_b")
        assert ".ipynb" not in text

    def test_a_chapter_page_offers_its_notebook_and_no_other_page_does(self):
        folder = "src/pysuto/tutorial"
        page = f"{folder}/03_constraints"
        assert N.download_target(page, folder) == "03_constraints.ipynb"
        assert N.download_target(f"{folder}/README", folder) is None
        assert N.download_target("docs/architecture", folder) is None

    def test_a_page_with_a_figure_gets_the_script_first(self):
        body = '<div class="pysuto-plotly"></div>'
        assert N.with_plotly_script(body, "x.js").startswith('<script src="x.js">')
        assert N.with_plotly_script("<p>a</p>", "x.js") == "<p>a</p>"
