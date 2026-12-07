"""conf.py
=========
Sphinx configuration of the documentation site. The repository root is the source
directory and this folder is the configuration directory (``-c docs/site``), so each page
renders a tracked file where it is. The folder holds navigation and configuration only;
the link rewrite and the scope check are the plain functions of ``tools/docs_site.py``.
"""
from __future__ import annotations

import inspect
import os
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path

from docutils import nodes
from pygments.lexers import JsonLexer
from sphinx import addnodes
from sphinx.errors import ExtensionError
from sphinx.highlighting import lexers
from sphinx.util import logging

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))
import api_surface  # noqa: E402
import docs_lite  # noqa: E402
import docs_notebook  # noqa: E402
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

# ── API reference: the declared public surface, from its docstrings ───────────
# ``tools/api_surface.py`` holds the selection rule: the names of the module reference in
# docs/architecture.md and the ``__all__`` of their modules. The pages are generated into
# ``docs/site/api/`` (untracked) when the build starts. numpydoc checks every documented
# name; a name of ``docs/site/api_exclusions/<unit>.txt`` is skipped until the docstring
# ticket of its unit empties the file.
extensions += ["sphinx.ext.autodoc", "sphinx.ext.intersphinx", "numpydoc"]
include_patterns += ["docs/site/api/*.md"]
API_DIR = os.path.join(REPO_ROOT, "docs", "site", "api")
with open(os.path.join(REPO_ROOT, "docs", "architecture.md"), encoding="utf-8") as _fh:
    _ENTRIES = api_surface.surface(api_surface.parse_module_reference(_fh.read()))

autodoc_member_order = "bysource"
autodoc_typehints    = "none"           # the docstring's types are the contract
intersphinx_mapping  = {
    "python" : ("https://docs.python.org/3", None),
    "numpy"  : ("https://numpy.org/doc/stable/", None),
    "scipy"  : ("https://docs.scipy.org/doc/scipy/", None),
    "pandas" : ("https://pandas.pydata.org/docs/", None),
}
# A docstring may name a function that is internal, so no page documents it.
nitpick_ignore              = [("py:func", "pysuto.constraints.activation.rows_at")]
autosummary_generate        = False     # numpydoc loads autosummary; no stub pages
numpydoc_show_class_members = False
# Summary (one line), Parameters (entry, type, description) and Returns.
numpydoc_validation_checks  = {"GL08", "SS01", "SS06", "PR01", "PR04", "PR07", "RT01"}
numpydoc_xref_param_type    = True
# Words of a type line that name no object: they stay plain text.
numpydoc_xref_ignore        = {
    "optional", "default", "of", "or", "and", "in", "to", "with", "for", "None", "shape",
    "mapping", "sequence", "callable", "array-like", "iterable", "all", "True", "False",
}
numpydoc_xref_aliases       = {
    "ndarray"       : "numpy.ndarray",
    "np.ndarray"    : "numpy.ndarray",
    "DataFrame"     : "pandas.DataFrame",
    "pd.DataFrame"  : "pandas.DataFrame",
    "Series"        : "pandas.Series",
    "pd.Series"     : "pandas.Series",
    "Index"         : "pandas.Index",
    "pd.Index"      : "pandas.Index",
    "csr_matrix"    : "scipy.sparse.csr_matrix",
    "sp.csr_matrix" : "scipy.sparse.csr_matrix",
    "csc_matrix"    : "scipy.sparse.csc_matrix",
    "sp.csc_matrix" : "scipy.sparse.csc_matrix",
    "coo_matrix"    : "scipy.sparse.coo_matrix",
    "sp.coo_matrix" : "scipy.sparse.coo_matrix",
}
_EXCLUSIONS = api_surface.read_exclusions(os.path.join(REPO_ROOT, "docs", "site",
                                                       "api_exclusions"))
# A constant has no docstring of its own for numpydoc to check; it is not validated.
numpydoc_validation_exclude = set(api_surface.exclusion_patterns(
    [name for names in _EXCLUSIONS.values() for name in names]
    + [e.path for e in _ENTRIES if e.kind == "data"]))

# A type that names a documented class links to its page.
numpydoc_xref_aliases.update(
    {e.path.rsplit(".", 1)[1]: e.path for e in _ENTRIES if e.kind == "class"})


def _write_api_pages(app):
    """Write one page per row of the module reference, and the index, into ``API_DIR``."""
    entries = _ENTRIES
    shutil.rmtree(API_DIR, ignore_errors=True)
    os.makedirs(API_DIR)
    pages = api_surface.api_pages(entries)
    pages["index"] = api_surface.api_index(entries)
    for name, source in pages.items():
        with open(os.path.join(API_DIR, name + ".md"), "w", encoding="utf-8") as fh:
            fh.write(source)


# ── Tutorial: the chapters are pages that show their stored outputs ───────────
# The build never runs a notebook (``nb_execution_mode``). The reader draws the one
# Plotly figure of chapter 06 from its stored JSON with the site's own plotly.min.js.
extensions += ["myst_nb"]
nb_execution_mode = "off"
nb_custom_formats = {".ipynb": ["docs_notebook.read_notebook", {}]}
# The link check has no priority for an output that is only HTML (the figure of chapter 00,
# the Sankey of chapter 06), so it warns. It reads such an output as raw HTML.
nb_mime_priority_overrides = [("linkcheck", "text/html", 40)]
TUTORIAL = "src/pysuto/tutorial"
TUTORIAL_CHAPTERS = docs_notebook.tutorial_chapters(os.path.join(REPO_ROOT, TUTORIAL))
include_patterns += [f"{TUTORIAL}/README.md", f"{TUTORIAL}/[0-9][0-9]_*.ipynb"]
PAGES.update({f"{TUTORIAL}/README.md": f"{TUTORIAL}/README"})
PAGES.update({f"{TUTORIAL}/{name}": f"{TUTORIAL}/{Path(name).stem}"
              for name in TUTORIAL_CHAPTERS})
TUTORIAL_PAGES = tuple(PAGES[f"{TUTORIAL}/{name}"] for name in TUTORIAL_CHAPTERS) + (
    f"{TUTORIAL}/README",)


def _tutorial_toctree(app, docname, source):
    """List the chapters under the tutorial's README, which stays plain Markdown."""
    if docname == f"{TUTORIAL}/README":
        source[0] += docs_notebook.tutorial_toctree(TUTORIAL_CHAPTERS)


def _add_download_link(app, doctree):
    """Put a link to the chapter's ``.ipynb`` under its title."""
    docname = app.env.docname
    target = docs_notebook.download_target(docname, TUTORIAL)
    if target is None:
        return
    link = addnodes.download_reference(
        "", "Download this chapter (.ipynb)", reftarget=target, refdoc=docname,
        refexplicit=True)
    section = doctree.next_node(nodes.section)
    section.insert(1, nodes.paragraph("", "", link))
    section.insert(2, nodes.raw("", docs_lite.launch_markup(
        target, LITE_UNAVAILABLE, docname.count("/")), format="html"))


# ── Browser launch: a chapter opens in JupyterLite on the site's own Pyodide ──
# ``jupyterlite-sphinx`` builds the JupyterLite app into ``lite/`` at the end of the build;
# ``tools/docs_lite.py`` fills the folder it reads (``docs/site/lite/``): Pyodide and its
# packages, the wheel of this commit and a copy of each chapter that starts with its install
# cell. Nothing loads from another host (the build check below, ``lite_config_problems``).
# A chapter that cannot run says why and has no button.
extensions += ["jupyterlite_sphinx"]
jupyterlite_dir               = os.path.join(REPO_ROOT, "docs", "site", "lite")
jupyterlite_content_dir       = "docs/site/lite/contents"
jupyterlite_bind_ipynb_suffix = False   # myst-nb reads the chapters
JUPYTERLITE_SUBDIR            = "lite"  # where jupyterlite-sphinx puts the app
# Chapter -> why it cannot run in the browser. The notebooks are not changed.
LITE_UNAVAILABLE = {
    "06_psut_piot.ipynb": "It writes the Sankey as a PNG with kaleido, and kaleido needs a "
                          "Chrome that a browser cannot start. The page shows the stored "
                          "outputs.",
    "10_your_case.ipynb": "It starts a child process with python -m pysuto run, and a "
                          "browser cannot start a process.",
}


def _prepare_lite(app):
    """Fetch what the JupyterLite build needs, once the builder exists."""
    if app.builder.format == "html":
        docs_lite.prepare(
            jupyterlite_dir, REPO_ROOT, os.path.join(REPO_ROOT, jupyterlite_content_dir),
            [n for n in TUTORIAL_CHAPTERS if n not in LITE_UNAVAILABLE],
            os.path.join(REPO_ROOT, TUTORIAL))


def _check_lite(app, exception):
    """Fail the build when the built app would load anything from another host."""
    if exception is not None or app.builder.format != "html":
        return
    problems = docs_lite.lite_tree_problems(os.path.join(app.outdir, JUPYTERLITE_SUBDIR))
    if problems:
        raise ExtensionError(f"{len(problems)} loads from another host in JupyterLite "
                             "(first 10): " + "; ".join(problems[:10]))


def _drop_offsite_css(app, pagename, templatename, context, doctree):
    """Drop the Google Fonts style sheet that jupyterlite-sphinx adds to every page."""
    context["css_files"] = docs_lite.without_offsite_css(context["css_files"])


def _plotly_script(app, pagename, templatename, context, doctree):
    """Load the site's plotly.min.js on a page that draws a Plotly figure."""
    context["body"] = docs_notebook.with_plotly_script(
        context.get("body", ""), context["pathto"]("_static/plotly.min.js", 1))


def _copy_plotly_js(app, exception):
    """Copy plotly.js from the ``plotly`` package into the built site's static files."""
    if exception is None and app.builder.format == "html":
        from plotly.offline import get_plotlyjs

        with open(os.path.join(app.outdir, "_static", "plotly.min.js"), "w",
                  encoding="utf-8") as fh:
            fh.write(get_plotlyjs())


_EXCLUDED = re.compile("|".join(numpydoc_validation_exclude))


def _show_excluded_docstring_as_text(app, what, name, obj, options, lines):
    """Show the docstring of an excluded name as plain text, not as reStructuredText.

    Such a docstring may not be numpydoc yet, so its markup is not checked; the
    docstring ticket of its unit removes the name from its file and with it this rule.
    The rule runs after numpydoc and replaces its text with the original docstring.
    """
    original = inspect.getdoc(obj)
    if _EXCLUDED.search(name) and original:
        lines[:] = [".. code-block:: text", ""]
        lines += [f"   {x}" for x in original.splitlines()]


def _warn_stale_exclusions(app):
    """Warn about a name on an exclusion file that passes the check."""
    for unit, names in _EXCLUSIONS.items():
        for name in api_surface.stale_exclusions(
                names, lambda n: api_surface.breaks_check(n, numpydoc_validation_checks)):
            logger.warning(f"{name} passes the docstring check: remove it from "
                           f"docs/site/api_exclusions/{unit}.txt")


# ── Math: MathJax comes from the site's own static files ─────────────────────
# ``sphinx-mathjax-offline`` ships MathJax 3 with its fonts in a pip package and copies it
# into ``_static/mathjax`` at the end of the build, like plotly.js; Sphinx's default loads
# MathJax from a CDN.
extensions += ["sphinx-mathjax-offline"]


def _built_pages(outdir):
    """Yield the path, relative to ``outdir``, and the HTML of each built page."""
    for root, _, files in os.walk(outdir):
        for name in files:
            if name.endswith(".html"):
                path = os.path.join(root, name)
                with open(path, encoding="utf-8") as fh:
                    yield os.path.relpath(path, outdir), fh.read()


def _check_no_external_load(app, exception):
    """Fail the build when a built page loads a script, style sheet or file elsewhere."""
    if exception is not None or app.builder.format != "html":
        return
    found = [(page, tag, url) for page, text in _built_pages(app.outdir)
             for tag, url in docs_site.external_loads(text)]
    if found:
        lines = "; ".join(f"{page}: <{tag}> {url}" for page, tag, url in found[:10])
        raise ExtensionError(f"{len(found)} loads from another host (first 10): {lines}")


def _check_links_have_text(app, exception):
    """Fail the build when a link of a built page shows no text."""
    if exception is not None or app.builder.format != "html":
        return
    found = [(page, href) for page, text in _built_pages(app.outdir)
             for href in docs_site.empty_links(text)]
    if found:
        lines = "; ".join(f"{page}: {href}" for page, href in found[:10])
        raise ExtensionError(f"{len(found)} links show no text (first 10): {lines}")


def _write_root_redirect(app, exception):
    """Give the root of the site an ``index.html`` that sends the reader to the home page."""
    if exception is not None or app.builder.format != "html":
        return
    path = os.path.join(app.outdir, "index.html")
    if os.path.exists(path):
        return
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(docs_site.root_redirect(app.builder.get_target_uri(app.config.root_doc)))


# ── Theme: no analytics, no web font, no third-party script ───────────────────
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "icon_links": [{"name": "GitHub", "url": REPO_URL, "icon": "fa-brands fa-github"}],
}

# workflow.md fences its commented JSON as ``jsonc``; Pygments' JSON lexer reads the
# comments.
lexers["jsonc"] = JsonLexer()

# ── Scope check: method pages name no term of the application ─────────────────
# The pages that are not case-neutral: the check skips them. Every method page is
# case-neutral, so the list starts empty; a page joins it only to wait for its cleanup.
SCOPE_EXCLUDED = ()
# The API pages of a docstring unit are checked once its exclusion file is empty: its
# docstring ticket then also clears the application's terms from its docstrings.
SCOPE_EXCLUDED += tuple(f"docs/site/api/{row}" for row in {e.row for e in _ENTRIES}
                        if _EXCLUSIONS[api_surface.unit_of(row)])
# The tutorial's chapters and index are its own words, not method pages.
SCOPE_EXCLUDED += TUTORIAL_PAGES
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

# ── Link check (-b linkcheck): each entry gives its reason ────────────────────
# A link to the repository at the build's ref: the link rewrite checks it against the
# tracked files of that ref, and GitHub limits the rate of requests to it.
linkcheck_ignore = ([rf"^{re.escape(REPO_URL)}/(blob|tree)/{re.escape(BUILD_REF)}/"]
                    if TRACKED is not None else [])
# GitHub adds the id of a heading of a Markdown file with a script, so the page that
# linkcheck reads has none. tests/copper/test_readme_links.py checks these anchors.
linkcheck_anchors_ignore_for_url = [r"^https://github\.com/[^/]+/[^/]+/blob/"]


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
        # MyST's resolver takes the link text from the children of the first child, as
        # MyST wraps it itself: bare text there would show an empty link.
        text = nodes.inline("", "", *ref.children, classes=["xref", "myst"])
        xref = addnodes.pending_xref(
            "", text, refdomain="doc", reftarget=target,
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
    app.connect("builder-inited", _write_api_pages)
    app.connect("autodoc-process-docstring", _show_excluded_docstring_as_text,
                priority=900)
    app.connect("builder-inited", _warn_stale_exclusions)
    app.connect("doctree-read", _rewrite_links)
    app.connect("source-read", _tutorial_toctree)
    app.connect("doctree-read", _add_download_link, priority=400)
    app.connect("html-page-context", _plotly_script)
    app.connect("build-finished", _copy_plotly_js)
    app.connect("builder-inited", _prepare_lite)
    app.connect("html-page-context", _drop_offsite_css)
    app.connect("build-finished", _check_lite, priority=900)  # after the lite build
    app.connect("build-finished", _write_root_redirect)
    app.connect("build-finished", _check_no_external_load)
    app.connect("build-finished", _check_links_have_text)
    app.connect("doctree-resolved", _check_scope)
    return {"parallel_read_safe": True}
