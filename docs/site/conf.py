"""conf.py
=========
Sphinx configuration of the documentation site. The repository root is the source
directory and this folder is the configuration directory (``-c docs/site``), so each page
renders a tracked file where it is. The folder holds navigation and configuration only;
the link rewrite and the scope check are the plain functions of ``tools/docs_site.py``.
"""
from __future__ import annotations

import os
import posixpath
import subprocess
import sys

from docutils import nodes
from pygments.lexers import JsonLexer
from sphinx import addnodes
from sphinx.errors import ExtensionError
from sphinx.highlighting import lexers
from sphinx.util import logging

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))
import docs_site  # noqa: E402

logger = logging.getLogger(__name__)

# ── Project ───────────────────────────────────────────────────────────────────
project   = "pySUTO"
author    = "Florian Huber"
copyright = "Florian Huber"
REPO_URL  = "https://github.com/florihu/pySUTO"

# ── Pages: the tracked files that render in place ─────────────────────────────
root_doc         = "docs/site/index"
source_suffix    = {".md": "markdown"}
include_patterns = ["docs/site/index.md", "docs/architecture.md", "docs/workflow.md",
                    "GLOSSARY.md"]
# Source path of every page; README.md is the source of Home (included by index.md).
PAGES = {"README.md": "docs/site/index", "docs/architecture.md": "docs/architecture",
         "docs/workflow.md": "docs/workflow", "GLOSSARY.md": "GLOSSARY"}

# ── Markdown ──────────────────────────────────────────────────────────────────
extensions = ["myst_parser"]
myst_enable_extensions = ["dollarmath", "amsmath"]
myst_heading_anchors   = 6              # GitHub's heading slugs
myst_all_links_external = True          # every link goes through the rewrite below

# ── Theme: no analytics, no web font, no third-party script ───────────────────
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "icon_links": [{"name": "GitHub", "url": REPO_URL, "icon": "fa-brands fa-github"}],
}

# workflow.md fences its commented JSON as ``jsonc``; Pygments' JSON lexer reads the
# comments.
lexers["jsonc"] = JsonLexer()

# ── Scope check: method pages name no term of the application ─────────────────
# The pages that are not case-neutral yet: the check skips them, and a page leaves the
# list when it names no term of the application.
SCOPE_EXCLUDED = ("docs/architecture", "docs/workflow", "GLOSSARY")
# The one mention that passes, on Home only: the link to the application folder.
SCOPE_ALLOWED = {"docs/site/index": ("the copper application",)}


def _build_ref() -> tuple[str, bool]:
    """Return the ref the site is built from and whether it is the ``main`` fallback.

    ``PYSUTO_DOCS_REF`` names a tag or commit; else the checkout's HEAD commit.
    """
    ref = os.environ.get("PYSUTO_DOCS_REF")
    if ref:
        return ref, False
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True,
                             capture_output=True, text=True)
        return out.stdout.strip(), False
    except (OSError, subprocess.CalledProcessError):
        return "main", True


BUILD_REF, REF_IS_FALLBACK = _build_ref()


def _tracked() -> "frozenset | None":
    """Return the tracked paths (``git ls-files``), or ``None`` without git metadata."""
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=REPO_ROOT, check=True,
                             capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return docs_site.tracked_paths(n for n in out.stdout.split("\0") if n)


TRACKED = _tracked()


def _repo_path(app, node) -> str:
    """Repo-relative path of the file a node was parsed from (an included file too)."""
    source = node.source or app.env.doc2path(app.env.docname)
    return posixpath.relpath(source.replace(os.sep, "/"), REPO_ROOT.replace(os.sep, "/"))


def _rewrite_links(app, doctree):
    """Send each relative link to a page, or to GitHub at the build's ref."""
    for ref in list(doctree.findall(nodes.reference)):
        href = ref.get("refuri")
        if href is None:
            continue
        try:
            link = docs_site.resolve_link(href, _repo_path(app, ref), PAGES, REPO_URL,
                                          BUILD_REF, TRACKED)
        except ValueError as err:
            logger.warning(str(err), location=ref)
            continue
        if link.kind == "external":
            ref["refuri"] = link.target
            ref["internal"] = False
            continue
        target = link.target or app.env.docname
        xref = addnodes.pending_xref(
            "", *ref.children, refdomain="doc", reftarget=target,
            reftargetid=link.anchor or None, refdoc=app.env.docname, reftype="myst",
            refexplicit=True)
        ref.replace_self(xref)


def _warn_ref_fallback(app):
    if REF_IS_FALLBACK:
        logger.warning("no git metadata and no PYSUTO_DOCS_REF: links to GitHub use the "
                       "ref 'main'")
    if TRACKED is None:
        logger.warning("no git metadata: links to GitHub are not checked against the "
                       "tracked files")


def _check_scope(app, doctree, docname):
    """Fail the build, with or without ``-W``, when a method page names a term."""
    found = docs_site.scope_violations(
        {docname: doctree.astext()}, SCOPE_EXCLUDED, SCOPE_ALLOWED)
    if found:
        lines = "; ".join(f"{term!r} on text line {line}" for _, term, line in found)
        raise ExtensionError(f"scope: {docname} names the application: {lines}")


def setup(app):
    app.connect("builder-inited", _warn_ref_fallback)
    app.connect("doctree-read", _rewrite_links)
    app.connect("doctree-resolved", _check_scope)
    return {"parallel_read_safe": True}
