"""test_docs_site_home.py
========================
The Home page of the documentation site is README.md cut by its ``docs-site`` comments.
Each include of ``docs/site/index.md`` names a marker pair that stands once in the README,
and the text between the markers names no term of the application. The test sits here
because the README links into ``scripts/``.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import docs_site as D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
INCLUDE = re.compile(
    r"```\{include\} \.\./\.\./README\.md\n:start-after: (.+)\n:end-before: (.+)\n```")


def _slices():
    readme = REPO / "README.md"
    index = REPO / "docs" / "site" / "index.md"
    if not (readme.is_file() and index.is_file()):
        pytest.skip("the README and docs/site are not part of this tree")
    text = readme.read_text(encoding="utf-8")
    pairs = INCLUDE.findall(index.read_text(encoding="utf-8"))
    return text, pairs


def test_home_includes_the_four_marker_pairs():
    _, pairs = _slices()
    names = [start.split(":")[1].strip().rstrip(" ->") for start, _ in pairs]
    assert sorted(names) == ["about", "cite", "how", "start"]


def test_each_marker_stands_once_and_in_order():
    text, pairs = _slices()
    for start, end in pairs:
        assert text.count(start) == 1 and text.count(end) == 1, (start, end)
        assert text.index(start) < text.index(end), (start, end)


def test_home_text_of_the_readme_names_no_term_of_the_application():
    text, pairs = _slices()
    home = "\n".join(text.split(s, 1)[1].split(e, 1)[0] for s, e in pairs)
    assert D.scope_violations({"docs/site/index": home}, excluded=()) == []
