"""test_readme_links.py
=====================
Every relative link of the documentation set points at a file or directory of the
repository (#191): README.md, docs/architecture.md, docs/workflow.md, scripts/README.md
(#305) and CONTRIBUTING.md (#339). A commit that touches only one of them runs these tests.

The anchor of a link to a Markdown file, and of a tutorial chapter's link to the repository
on GitHub, names a heading of that file as GitHub writes its id. The site sends such a link
to GitHub, which adds the id with a script, so the site's link check cannot see it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LINK = re.compile(r"\]\(([^)\s]+)")
HEADING = re.compile(r"#{1,6}\s+(.*?)\s*#*\s*$")
EXPLICIT_ID = re.compile(r"""<a\s+(?:id|name)=["']([^"']+)["']""")


def _relative_targets(readme: str) -> list:
    targets = (m.group(1).split("#")[0] for m in LINK.finditer(readme))
    return sorted({t for t in targets if t and not t.startswith(("http", "mailto:"))})


def _heading_ids(text: str) -> set:
    """Return the ids GitHub gives the headings of a Markdown text, and its explicit ids.

    GitHub keeps the text of a heading's links and lowercases it. It drops every character
    but letters, digits, spaces, hyphens and underscores, and turns each space into a hyphen.
    A repeated id gets ``-1``, ``-2``. A line in a code fence is no heading.
    """
    ids, seen, fenced = set(), {}, False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        heading = None if fenced else HEADING.match(line)
        if heading:
            title = re.sub(r"<[^>]+>", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1",
                                                    heading.group(1)))
            slug  = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
            ids.add(f"{slug}-{seen[slug]}" if slug in seen else slug)
            seen[slug] = seen.get(slug, 0) + 1
    return ids | set(EXPLICIT_ID.findall(text))


DOCUMENTS = ("README.md", "docs/architecture.md", "docs/workflow.md", "scripts/README.md",
             "CONTRIBUTING.md")


@pytest.mark.parametrize("name", DOCUMENTS)
def test_every_relative_link_of_the_document_resolves(name):
    document = REPO / name
    if not document.is_file():
        pytest.skip(name + " is not part of this tree")
    targets = _relative_targets(document.read_text(encoding="utf-8"))
    assert targets
    assert [t for t in targets if not (document.parent / t).exists()] == []


def test_the_link_finder_ignores_urls_and_anchors():
    text = "[a](docs/x.md#s) [b](https://x.org/y) [c](#top) [d](mailto:z@z.org)"
    assert _relative_targets(text) == ["docs/x.md"]


def test_the_pre_commit_hook_runs_the_readme_tests_on_a_commit_to_any_document():
    """The hook's README-only trigger names every document these tests check."""
    hook    = (REPO / ".githooks" / "pre-commit").read_text(encoding="utf-8")
    trigger = next(ln for ln in hook.splitlines() if "grep -qxE" in ln).split("'")[1]
    assert [name for name in DOCUMENTS if not re.fullmatch(trigger, name)] == []


def test_heading_ids_follow_github():
    text = ("# A: b & c\n## Stage 1 — [feeds](x.md)\n```bash\n# not a heading\n```\n"
            "## A: b & c\n<a id=\"ref-x\"></a>\n")
    assert _heading_ids(text) == {"a-b--c", "stage-1--feeds", "a-b--c-1", "ref-x"}


@pytest.mark.parametrize("name", DOCUMENTS)
def test_every_anchor_of_the_document_names_a_heading_of_its_target(name):
    document = REPO / name
    if not document.is_file():
        pytest.skip(name + " is not part of this tree")
    missing = []
    for href in (m.group(1) for m in LINK.finditer(document.read_text(encoding="utf-8"))):
        path, _, anchor = href.partition("#")
        target = document.parent / path if path else document
        if (anchor and not href.startswith(("http", "mailto:")) and target.suffix == ".md"
                and target.is_file()
                and anchor not in _heading_ids(target.read_text(encoding="utf-8"))):
            missing.append(href)
    assert missing == []


def test_every_anchor_of_a_tutorial_link_to_the_repository_names_a_heading():
    """The chapters link the repository's Markdown on GitHub at ``main``."""
    link = re.compile(r"https://github\.com/florihu/pySUTO/blob/main/([^)\s\"#\\]+\.md)#"
                      r"([^)\s\"\\]+)")
    checked, missing = 0, []
    for notebook in sorted((REPO / "src" / "pysuto" / "tutorial").glob("*.ipynb")):
        for path, anchor in link.findall(notebook.read_text(encoding="utf-8")):
            checked += 1
            if anchor not in _heading_ids((REPO / path).read_text(encoding="utf-8")):
                missing.append(f"{notebook.name}: {path}#{anchor}")
    assert checked
    assert missing == []
