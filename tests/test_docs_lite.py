"""test_docs_lite.py
===================
``tools/docs_lite.py`` and the browser launch of the documentation site
(``docs/site/conf.py``): a chapter opens in JupyterLite on a Pyodide distribution that the
site serves itself, and a chapter that cannot run in the browser says why. None of it needs
Sphinx, a network or a browser.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import docs_lite as L  # noqa: E402
import docs_notebook  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = ROOT / "src" / "pysuto" / "tutorial"
CONF = ROOT / "docs" / "site" / "conf.py"


def _package(name, file_name, depends=(), data=b"x"):
    return {"name": name, "file_name": file_name, "depends": list(depends),
            "sha256": hashlib.sha256(data).hexdigest()}


LOCK = {
    "info": {"python": "3.14.2"},
    "packages": {
        "numpy":   _package("numpy", "numpy.whl"),
        "scipy":   _package("scipy", "scipy.whl", ["numpy"]),
        "pandas":  _package("pandas", "pandas.whl", ["numpy", "python-dateutil"]),
        "python-dateutil": _package("python-dateutil", "dateutil.whl", ["six"]),
        "six":     _package("six", "six.whl"),
        "prompt-toolkit": _package("prompt-toolkit", "pt.whl"),
        "astropy": _package("astropy", "astropy.whl", ["numpy"]),
    },
}


class TestClosure:
    def test_it_follows_the_dependencies_and_normalises_their_names(self):
        lock = {"packages": {
            "a": _package("a", "a.whl", ["Prompt_Toolkit"]),
            "prompt-toolkit": _package("prompt-toolkit", "pt.whl")}}
        assert L.lock_closure(lock["packages"], ["a"]) == ["a", "prompt-toolkit"]

    def test_it_returns_each_package_once_in_name_order(self):
        assert L.lock_closure(LOCK["packages"], ["pandas", "scipy"]) == [
            "numpy", "pandas", "python-dateutil", "scipy", "six"]

    def test_a_root_that_the_distribution_lacks_raises(self):
        with pytest.raises(KeyError, match="clarabel"):
            L.lock_closure(LOCK["packages"], ["clarabel"])

    def test_the_trimmed_lock_keeps_the_info_and_only_the_closure(self):
        trimmed = L.trimmed_lock(LOCK, ["scipy"])
        assert trimmed["info"] == LOCK["info"]
        assert sorted(trimmed["packages"]) == ["numpy", "scipy"]
        assert len(LOCK["packages"]) == 7                    # the input is not changed


class TestAssemble:
    def _core(self, tmp_path):
        core = tmp_path / "core"
        core.mkdir()
        (core / "pyodide.mjs").write_text("// module")
        (core / "pyodide-lock.json").write_text(json.dumps(LOCK))
        return core

    def test_the_distribution_holds_the_core_the_closure_and_a_trimmed_lock(self, tmp_path):
        asked = []

        def fetch(file_name):
            asked.append(file_name)
            return b"x"

        dest = tmp_path / "pyodide"
        L.assemble_pyodide(self._core(tmp_path), dest, ["scipy"], fetch)

        assert sorted(asked) == ["numpy.whl", "scipy.whl"]
        assert (dest / "pyodide.mjs").read_text() == "// module"
        assert (dest / "numpy.whl").read_bytes() == b"x"
        assert sorted(json.loads((dest / "pyodide-lock.json").read_text())["packages"]) \
            == ["numpy", "scipy"]

    def test_a_file_whose_hash_differs_from_the_lock_raises(self, tmp_path):
        with pytest.raises(ValueError, match="numpy.whl"):
            L.assemble_pyodide(self._core(tmp_path), tmp_path / "pyodide", ["numpy"],
                               lambda name: b"tampered")

    def test_an_old_distribution_is_replaced(self, tmp_path):
        dest = tmp_path / "pyodide"
        dest.mkdir()
        (dest / "stale.whl").write_bytes(b"old")
        L.assemble_pyodide(self._core(tmp_path), dest, ["numpy"], lambda name: b"x")
        assert not (dest / "stale.whl").exists()


class TestLiteNotebook:
    NB = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "cells": [
              {"cell_type": "markdown", "metadata": {}, "source": ["# Title"]},
              {"cell_type": "code", "metadata": {}, "execution_count": 3,
               "source": ["print(1)"],
               "outputs": [{"output_type": "stream", "name": "stdout", "text": ["1\n"]}]}]}

    def test_the_first_cell_installs_the_package_and_the_chapter_follows(self):
        nb = L.lite_notebook(self.NB, "01_datafeed.ipynb")
        first = nb["cells"][0]
        assert first["cell_type"] == "code"
        assert first["source"].startswith("%pip install -q pysuto\n")
        assert [c["source"] for c in nb["cells"][1:-1]] == [
            c["source"] for c in self.NB["cells"]]

    def test_the_last_cell_marks_the_chapter_as_run(self):
        last = L.lite_notebook(self.NB, "01_datafeed.ipynb")["cells"][-1]
        assert ".done_01_datafeed" in last["source"]

    def test_the_outputs_and_the_counts_are_cleared(self):
        nb = L.lite_notebook(self.NB, "01_datafeed.ipynb")
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert all(c["outputs"] == [] and c["execution_count"] is None for c in code)

    def test_the_input_is_not_changed(self):
        before = json.dumps(self.NB, sort_keys=True)
        L.lite_notebook(self.NB, "01_datafeed.ipynb", ["00_world.ipynb"])
        assert json.dumps(self.NB, sort_keys=True) == before

    def test_the_install_cell_is_valid_nbformat(self):
        nbformat = pytest.importorskip("nbformat")
        nb = nbformat.from_dict(L.lite_notebook(self.NB, "01_datafeed.ipynb"))
        nbformat.validate(nb)

    def _run_check(self, tmp_path, monkeypatch, required, done):
        """Run the check lines of the install cell in a folder with the given markers."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "runs").mkdir()
        for name in done:
            (tmp_path / "runs" / f".done_{name}").touch()
        source = L.lite_notebook(self.NB, "04_solver.ipynb", required)["cells"][0]["source"]
        exec(source.split("\n", 1)[1], {})

    def test_an_earlier_chapter_that_has_not_run_stops_the_cell_and_is_named(
        self, tmp_path, monkeypatch,
    ):
        with pytest.raises(RuntimeError, match="Run chapter 01_datafeed first"):
            self._run_check(tmp_path, monkeypatch,
                            ["00_world.ipynb", "01_datafeed.ipynb"], ["00_world"])

    def test_the_check_passes_when_every_earlier_chapter_has_run(
        self, tmp_path, monkeypatch,
    ):
        self._run_check(tmp_path, monkeypatch, ["00_world.ipynb", "01_datafeed.ipynb"],
                        ["00_world", "01_datafeed"])

    def test_the_first_chapter_requires_nothing(self, tmp_path, monkeypatch):
        self._run_check(tmp_path, monkeypatch, [], [])


class TestLaunchMarkup:
    SKIPPED = {"06_psut_piot.ipynb": "It needs kaleido <and> a Chrome."}

    def test_a_chapter_that_can_run_has_the_button_the_order_and_the_stage_5_note(self):
        markup = L.launch_markup("04_solver.ipynb", self.SKIPPED, depth=3)
        assert ">Run in the browser</a>" in markup
        assert 'href="../../../lite/notebooks/index.html?path=04_solver.ipynb"' in markup
        assert "Run the chapters in order, starting at 00." in markup
        assert "Stage 4 stays within 1e-6" in markup
        assert "does not run in the browser" not in markup

    def test_a_chapter_that_cannot_run_has_the_note_with_its_reason_and_no_button(self):
        markup = L.launch_markup("06_psut_piot.ipynb", self.SKIPPED, depth=3)
        assert "This chapter does not run in the browser." in markup
        assert "It needs kaleido &lt;and&gt; a Chrome." in markup
        assert "Run in the browser" not in markup and "<a " not in markup


class TestLiteConfig:
    GOOD = {"jupyter-config-data": {"litePluginSettings": {
        "@jupyterlite/pyodide-kernel-extension:kernel": {
            "pyodideUrl": "./static/pyodide/pyodide.mjs", "disablePyPIFallback": True}}}}

    @staticmethod
    def _settings(config):
        return config["jupyter-config-data"]["litePluginSettings"][L.KERNEL_PLUGIN]

    def test_a_local_pyodide_without_the_pypi_fallback_passes(self):
        assert L.lite_config_problems(self.GOOD) == []

    def test_a_pyodide_from_another_host_is_a_problem(self):
        bad = json.loads(json.dumps(self.GOOD))
        self._settings(bad)["pyodideUrl"] = "https://cdn.jsdelivr.net/pyodide/pyodide.mjs"
        assert any("pyodideUrl" in p for p in L.lite_config_problems(bad))

    def test_no_pyodide_url_is_a_problem_in_the_root_file_only(self):
        assert any("pyodideUrl" in p for p in L.lite_config_problems(
            {"jupyter-config-data": {}}))
        assert L.lite_config_problems({"jupyter-config-data": {}}, root=False) == []

    def test_the_pypi_fallback_left_on_is_a_problem(self):
        bad = json.loads(json.dumps(self.GOOD))
        self._settings(bad).pop("disablePyPIFallback")
        assert any("disablePyPIFallback" in p for p in L.lite_config_problems(bad))

    def test_a_url_of_another_host_in_any_key_is_a_problem(self):
        bad = json.loads(json.dumps(self.GOOD))
        bad["jupyter-config-data"]["fullStaticUrl"] = "https://example.org/build"
        bad["jupyter-config-data"]["list"] = ["./ok", "//example.org/x"]
        problems = L.lite_config_problems(bad)
        assert any("fullStaticUrl" in p for p in problems)
        assert any("list[1]" in p for p in problems)


class TestLiteTree:
    @staticmethod
    def _tree(tmp_path, app_config=None, html_text="<p>no load</p>"):
        (tmp_path / "jupyter-lite.json").write_text(json.dumps(TestLiteConfig.GOOD))
        (tmp_path / "lab").mkdir()
        (tmp_path / "lab" / "jupyter-lite.json").write_text(
            json.dumps(app_config or {"jupyter-config-data": {}}))
        (tmp_path / "lab" / "index.html").write_text(html_text)
        return tmp_path

    def test_a_clean_tree_has_no_problem(self, tmp_path):
        assert L.lite_tree_problems(self._tree(tmp_path)) == []

    def test_a_missing_root_file_is_a_problem_not_an_exception(self, tmp_path):
        assert any("missing" in p for p in L.lite_tree_problems(tmp_path))

    def test_the_file_of_an_app_is_read_too(self, tmp_path):
        bad = {"jupyter-config-data": {"litePluginSettings": {L.KERNEL_PLUGIN: {
            "pyodideUrl": "https://cdn.example.org/pyodide.mjs"}}}}
        problems = L.lite_tree_problems(self._tree(tmp_path, app_config=bad))
        assert any(p.startswith("lab/jupyter-lite.json") for p in problems)

    def test_a_script_of_another_host_in_an_html_page_is_a_problem(self, tmp_path):
        page = '<script src="https://cdn.example.org/x.js"></script>'
        problems = L.lite_tree_problems(self._tree(tmp_path, html_text=page))
        assert problems == ["lab/index.html: <script> https://cdn.example.org/x.js"]


class TestOffsiteCss:
    def test_a_style_sheet_of_another_host_is_dropped_and_the_order_kept(self):
        from types import SimpleNamespace as NS
        sheets = [NS(filename="_static/a.css"),
                  NS(filename="https://fonts.googleapis.com/css?family=Vibur"),
                  NS(filename="//example.org/b.css"), NS(filename="jupyterlite_sphinx.css")]
        kept = L.without_offsite_css(sheets)
        assert [c.filename for c in kept] == ["_static/a.css", "jupyterlite_sphinx.css"]


class TestExtraWheels:
    def test_every_wheel_has_a_pin_and_a_sha256_in_the_requirements(self):
        lines = L.extra_requirements().splitlines()
        assert len(lines) == len(L.EXTRA_WHEELS)
        for line in lines:
            assert re.fullmatch(r"[\w.]+==[\d.]+ --hash=sha256:[0-9a-f]{64}", line), line


class TestSiteConfiguration:
    @staticmethod
    def _values():
        found = {}
        for node in ast.parse(CONF.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and isinstance(node.targets[0], ast.Name):
                try:
                    found[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
        return found

    def test_a_chapter_that_cannot_run_names_a_chapter_and_a_reason(self):
        chapters = set(docs_notebook.tutorial_chapters(TUTORIAL))
        skipped = self._values()["LITE_UNAVAILABLE"]
        assert set(skipped) <= chapters
        assert all(len(reason.split()) >= 4 for reason in skipped.values())

    def test_the_chapters_that_need_a_child_process_or_kaleido_are_among_them(self):
        assert {"06_psut_piot.ipynb", "10_your_case.ipynb"} <= set(
            self._values()["LITE_UNAVAILABLE"])

    def test_the_site_gives_each_chapter_the_note_or_the_button(self):
        skipped = self._values()["LITE_UNAVAILABLE"]
        for chapter in docs_notebook.tutorial_chapters(TUTORIAL):
            markup = L.launch_markup(chapter, skipped, depth=3)
            assert ("Run in the browser" in markup) == (chapter not in skipped), chapter
            assert ("does not run in the browser" in markup) == (chapter in skipped)
            assert ("starting at 00" in markup) == (chapter not in skipped)

    def test_the_button_opens_the_chapter_in_the_notebooks_app(self):
        assert L.lite_target("04_solver.ipynb") \
            == "notebooks/index.html?path=04_solver.ipynb"

    def test_the_tracked_lite_settings_turn_the_pypi_fallback_off(self):
        settings = json.loads((ROOT / "docs" / "site" / "lite" / "jupyter-lite.json")
                              .read_text(encoding="utf-8"))
        plugin = settings["jupyter-config-data"]["litePluginSettings"][L.KERNEL_PLUGIN]
        assert plugin["disablePyPIFallback"] is True
