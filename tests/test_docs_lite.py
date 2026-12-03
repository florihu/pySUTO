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
    NB = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3"}},
          "cells": [
              {"cell_type": "markdown", "metadata": {}, "source": ["# Title"]},
              {"cell_type": "code", "metadata": {}, "execution_count": 3,
               "source": ["print(1)"],
               "outputs": [{"output_type": "stream", "name": "stdout", "text": ["1\n"]}]}]}

    def test_the_first_cell_installs_the_package_and_the_rest_follows(self):
        nb = L.lite_notebook(self.NB)
        first = nb["cells"][0]
        assert first["cell_type"] == "code"
        assert first["source"] == "%pip install -q pysuto"
        assert [c["source"] for c in nb["cells"][1:]] == [c["source"] for c in self.NB["cells"]]

    def test_the_outputs_and_the_counts_are_cleared(self):
        nb = L.lite_notebook(self.NB)
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert all(c["outputs"] == [] and c["execution_count"] is None for c in code)

    def test_the_input_is_not_changed(self):
        before = json.dumps(self.NB, sort_keys=True)
        L.lite_notebook(self.NB)
        assert json.dumps(self.NB, sort_keys=True) == before

    def test_the_install_cell_is_valid_nbformat(self):
        nbformat = pytest.importorskip("nbformat")
        nb = nbformat.from_dict(L.lite_notebook(self.NB))
        nbformat.validate(nb)


class TestLiteConfig:
    GOOD = {"jupyter-config-data": {"litePluginSettings": {
        "@jupyterlite/pyodide-kernel-extension:kernel": {
            "pyodideUrl": "./static/pyodide/pyodide.mjs", "disablePyPIFallback": True}}}}

    def test_a_local_pyodide_without_the_pypi_fallback_passes(self):
        assert L.lite_config_problems(self.GOOD) == []

    def test_a_pyodide_from_another_host_is_a_problem(self):
        bad = json.loads(json.dumps(self.GOOD))
        settings = bad["jupyter-config-data"]["litePluginSettings"][L.KERNEL_PLUGIN]
        settings["pyodideUrl"] = "https://cdn.jsdelivr.net/pyodide/pyodide.mjs"
        assert any("pyodideUrl" in p for p in L.lite_config_problems(bad))

    def test_no_pyodide_url_is_a_problem(self):
        assert any("pyodideUrl" in p for p in L.lite_config_problems(
            {"jupyter-config-data": {}}))

    def test_the_pypi_fallback_left_on_is_a_problem(self):
        bad = json.loads(json.dumps(self.GOOD))
        bad["jupyter-config-data"]["litePluginSettings"][L.KERNEL_PLUGIN].pop(
            "disablePyPIFallback")
        assert any("disablePyPIFallback" in p for p in L.lite_config_problems(bad))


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

    def test_the_browser_button_text_and_target(self):
        assert L.lite_target("04_solver.ipynb") == "notebooks/index.html?path=04_solver.ipynb"

    def test_the_tracked_lite_settings_turn_the_pypi_fallback_off(self):
        settings = json.loads((ROOT / "docs" / "site" / "lite" / "jupyter-lite.json")
                              .read_text(encoding="utf-8"))
        plugin = settings["jupyter-config-data"]["litePluginSettings"][L.KERNEL_PLUGIN]
        assert plugin["disablePyPIFallback"] is True
