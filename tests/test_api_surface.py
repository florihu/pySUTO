"""test_api_surface.py
====================
``tools/api_surface.py``, the selection rule behind the API reference of the documentation
site: which names the reference documents, the pages it generates and the per-unit
exclusion list of the docstring check. None of it needs Sphinx.

The reference documents the declared public surface (the *Public API* column of the module
reference in docs/architecture.md, and the ``__all__`` of its modules), the same
declaration that ``tests/test_public_surface.py`` reads.
"""
from __future__ import annotations

import importlib
import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import api_surface as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "docs" / "architecture.md"
EXCLUSIONS = ROOT / "docs" / "site" / "api_exclusions"

TABLE = """\
intro
## Module reference

| File | Public API | Responsibility |
|---|---|---|
| [acc.py](../src/pysuto/acc.py) | `AccountingStructure`, `RuleSet` | The structure. |
| [scripts/copper.py](../scripts/copper.py) | `copper.CASE`, `CopperImp` | The application. |
| [_conditioning.py](../src/pysuto/_conditioning.py) | `Conditioning` | Private. |
| [constraints/](../src/pysuto/constraints/) | `ConstraintEngine`, `anchors`, `naming.ROW_META_COLS`, `check_<chapter>_<n>` | Package. |
| [a.py](../src/pysuto/a.py), [b.py](../src/pysuto/b.py) | `X`, `Y \\| Z` | Two files. |

## Import direction
| acc | nothing |
"""


def _surface():
    return A.surface(A.parse_module_reference(ARCH.read_text(encoding="utf-8")))


class TestParse:
    rows = {r.key: r for r in A.parse_module_reference(TABLE)}

    def test_application_rows_are_not_read(self):
        assert not any("copper" in key for key in self.rows)

    def test_a_row_keeps_its_names_in_column_order(self):
        assert self.rows["acc"].names == ("AccountingStructure", "RuleSet")

    def test_a_dotted_name_stays_dotted(self):
        assert "naming.ROW_META_COLS" in self.rows["constraints"].names

    def test_a_placeholder_is_dropped(self):
        names = self.rows["constraints"].names
        assert not any("<" in n or n.startswith("check_") for n in names)

    def test_a_cell_with_two_files_gives_a_row_per_file(self):
        assert self.rows["a"].names == self.rows["b"].names == ("X", "Y")

    def test_nothing_after_the_section_is_read(self):
        assert "acc" in self.rows and len(self.rows) == 5


class TestSurface:
    def test_every_name_of_the_column_resolves(self):
        assert _surface()      # raises ValueError and lists the names that do not

    def test_a_private_module_and_a_private_name_are_not_documented(self):
        for entry in _surface():
            assert not any(p.startswith("_") for p in entry.path.split("."))

    def test_known_names_get_their_declared_path(self):
        paths = {e.path for e in _surface()}
        assert {"pysuto.acc.AccountingStructure", "pysuto.impute.ImputationEngine",
                "pysuto.constraints.naming.ROW_META_COLS",
                "pysuto.diag.psut.write_sankey", "pysuto.tutorial.toy.CASE",
                "pysuto.tutorial.copy_tutorial"} <= paths

    def test_a_module_is_not_a_name(self):
        assert {e.kind for e in _surface()} <= {"class", "function", "data"}
        assert "pysuto.constraints.anchors" not in {e.path for e in _surface()}

    def test_every_all_name_of_a_row_module_is_documented(self):
        paths = {e.path.rsplit(".", 1)[1] for e in _surface()}
        for row in A.parse_module_reference(ARCH.read_text(encoding="utf-8")):
            mod = importlib.import_module("pysuto." + row.key)
            for name in getattr(mod, "__all__", ()):
                if not hasattr(getattr(mod, name), "__path__") and \
                        not type(getattr(mod, name)).__name__ == "module":
                    assert name in paths, f"{row.key}.{name}"

    def test_one_object_is_documented_once(self):
        paths = [e.path for e in _surface()]
        assert len(paths) == len(set(paths))
        edge = [p for p in paths if p.endswith(".expand_edge_index")]
        assert edge == ["pysuto.relation.edge_catalog.expand_edge_index"]

    def test_a_stale_name_raises(self):
        rows = A.parse_module_reference(TABLE.replace("`RuleSet`", "`NoSuchName`"))
        with pytest.raises(ValueError, match="NoSuchName"):
            A.surface([r for r in rows if r.key == "acc"])


class TestPages:
    def test_the_pages_name_every_name_of_the_surface_and_no_other(self):
        entries = _surface()
        pages = A.api_pages(entries)
        named = [m.group(1) for text in pages.values()
                 for m in re.finditer(r"^\.\. auto(?:class|function|data):: (\S+)$",
                                      text, re.MULTILINE)]
        assert sorted(named) == sorted(e.path for e in entries)

    def test_the_index_links_every_page(self):
        pages = A.api_pages(_surface())
        index = A.api_index(_surface())
        for page in pages:
            assert re.search(r"^%s$" % re.escape(page), index, re.MULTILINE), page

    def test_a_class_lists_its_members_and_a_function_does_not(self):
        entries = [A.Entry("pysuto.acc.AccountingStructure", "class", "acc"),
                   A.Entry("pysuto.acc.read_acc_spec_dir", "function", "acc")]
        text = A.api_pages(entries)["acc"]
        before, after = text.split(".. autofunction::")
        assert ":members:" in before
        assert ":members:" not in after


class TestUnits:
    def test_every_row_has_a_unit(self):
        for row in A.parse_module_reference(ARCH.read_text(encoding="utf-8")):
            if not row.key.startswith("_"):
                assert A.unit_of(row.key) in A.UNITS

    def test_an_unknown_row_raises(self):
        with pytest.raises(ValueError, match="nosuchmodule"):
            A.unit_of("nosuchmodule")


class TestExclusions:
    def test_every_unit_has_a_file_and_every_file_a_unit(self):
        assert sorted(p.stem for p in EXCLUSIONS.glob("*.txt")) == sorted(A.UNITS)

    def test_every_excluded_name_is_a_documented_name_of_its_own_unit(self):
        documented = {e.path: A.unit_of(e.row) for e in _surface()}
        for unit, names in A.read_exclusions(EXCLUSIONS).items():
            for name in names:
                assert documented.get(name) == unit, f"{name} is not a name of {unit}"

    def test_no_name_is_excluded_twice(self):
        names = [n for ns in A.read_exclusions(EXCLUSIONS).values() for n in ns]
        assert len(names) == len(set(names))

    def test_a_name_and_its_members_match_the_pattern_and_a_neighbour_does_not(self):
        pattern = re.compile("|".join(A.exclusion_patterns(["pysuto.acc.RuleSet"])))
        assert pattern.search("pysuto.acc.RuleSet")
        assert pattern.search("pysuto.acc.RuleSet.validate")
        assert not pattern.search("pysuto.acc.RuleSetter")
        assert not pattern.search("pysuto.conc.pysuto.acc.RuleSet")

    def test_a_comment_and_a_blank_line_are_not_names(self, tmp_path):
        (tmp_path / "input-layer.txt").write_text("# note\n\npysuto.acc.RuleSet  # why\n")
        got = A.read_exclusions(tmp_path)
        assert got["input-layer"] == ["pysuto.acc.RuleSet"]

    def test_a_name_that_passes_the_check_is_stale(self):
        failing = {"pysuto.acc.RuleSet", "pysuto.conc.WeightMatrix"}
        names = ["pysuto.acc.RuleSet", "pysuto.acc.read_acc_spec_dir",
                 "pysuto.conc.WeightMatrix"]
        assert A.stale_exclusions(names, failing.__contains__) == [
            "pysuto.acc.read_acc_spec_dir"]
