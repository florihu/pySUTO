"""docs_site.py
==============
The plain functions behind the documentation site (``docs/site/conf.py`` calls them;
the tests in ``tests/test_docs_site.py`` run them without Sphinx).

* ``resolve_link`` sends a relative link of a tracked file to the site page that renders
  the target, or to the target on GitHub at the commit or tag the site is built from.
* ``scope_violations`` finds the terms of the application in the text of the method pages.
* ``external_loads`` finds the scripts, style sheets and other files that a built page
  loads from another host. A link (``<a href>``) is not a load.
* ``empty_links`` finds the links of a built page that show no text.
* ``root_redirect`` is the page at the root of the built site that sends the reader to
  the home page.
"""
from __future__ import annotations

import html
import posixpath
import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence

# Terms of the copper application: its name, its sources and the module names of
# ``scripts/`` that do not carry one of them. Each matches as a whole word, any case.
SCOPE_TERMS = ("copper", "icsg", "baci", "crude ore", "crude_ore", "build_ore_grade",
               "build_trade_shares", "feedprep", "sweep_diag")

_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
# A term is a hit when no letter or digit touches it: "copper_feed" hits, "Bacillus" not.
_TERM = re.compile(
    "|".join(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(t) for t in SCOPE_TERMS),
    re.IGNORECASE)


@dataclass(frozen=True)
class Link:
    """Where a link goes. ``kind`` is ``page`` (``target`` is a docname), ``external``
    (``target`` is a URL, its ``#anchor`` included) or ``anchor`` (a heading of the same
    page); ``anchor`` is the fragment without its ``#``."""

    kind   : str
    target : str
    anchor : str


def tracked_paths(files: Iterable[str]) -> frozenset:
    """Return the tracked files and every folder that holds one, repo-relative."""
    paths = set()
    for name in files:
        paths.add(name)
        parent = posixpath.dirname(name)
        while parent:
            paths.add(parent)
            parent = posixpath.dirname(parent)
    return frozenset(paths)


def resolve_link(href: str, source: str, pages: Mapping[str, str], repo_url: str,
                 ref: str, tracked: Optional[frozenset] = None) -> Link:
    """Resolve ``href``, written in the repo-relative file ``source``.

    ``pages`` maps the repo-relative path of each file that is a page to its docname. A
    link to a page is a ``page`` link; a link to any other file or folder is a GitHub URL
    under ``repo_url`` at ``ref`` (``blob`` for a file, ``tree`` for a path ending in
    ``/``).
    ``tracked`` (from ``tracked_paths``) is the set a GitHub link must name; ``None`` skips
    that check. Raises ``ValueError`` for a link that leaves the repository or names a path
    that is not tracked.
    """
    if _SCHEME.match(href):
        return Link("external", href, "")
    path, _, anchor = href.partition("#")
    if not path:
        return Link("anchor", "", anchor)
    folder = path.endswith("/")
    if path.startswith("/"):
        full = posixpath.normpath(path[1:])
    else:
        full = posixpath.normpath(posixpath.join(posixpath.dirname(source), path))
    if full == ".." or full.startswith("../"):
        raise ValueError(f"link {href!r} in {source} leaves the repository")
    if full in pages:
        return Link("page", pages[full], anchor)
    if tracked is not None and full not in tracked:
        raise ValueError(f"link {href!r} in {source} is not a tracked file")
    kind = "tree" if folder else "blob"
    url = f"{repo_url}/{kind}/{ref}/{full}" + (f"#{anchor}" if anchor else "")
    return Link("external", url, "")


def scope_violations(pages: Mapping[str, str], excluded: Sequence[str],
                     allowed: Optional[Mapping[str, Sequence[str]]] = None,
                     ) -> list[tuple[str, str, int]]:
    """Return ``(page, term, line)`` for every term of the application in a page's text.

    ``pages`` maps a page name to its plain text. A page of ``excluded`` is not checked
    (it is not case-neutral yet). ``allowed`` maps a page name to phrases that pass on
    that page only: each is blanked before the scan. ``line`` counts from 1; ``term`` is
    the text found, in lower case.
    """
    found = []
    for page, text in pages.items():
        if page in excluded:
            continue
        for phrase in (allowed or {}).get(page, ()):
            text = text.replace(phrase, " " * len(phrase))
        for number, line in enumerate(text.splitlines(), 1):
            for hit in _TERM.finditer(line):
                found.append((page, hit.group(0).lower(), number))
    return found


_TAG = re.compile(r"<(script|link|img|iframe|source|audio|video|embed|object)\b[^>]*>",
                  re.IGNORECASE)
_URL_ATTR = re.compile(r"""\b(src|href|data)\s*=\s*["']((?:https?:)?//[^"']+)["']""",
                       re.IGNORECASE)
_LOADING_REL = re.compile(r"stylesheet|preload|modulepreload|prefetch|preconnect", re.I)


def external_loads(html: str) -> list[tuple[str, str]]:
    """Return ``(tag, url)`` for every file that a page loads from another host.

    A ``script``, ``img``, ``iframe`` or similar tag with an absolute ``src`` is a load,
    and so is a ``link`` whose ``rel`` is a style sheet or a preload. The ``href`` of an
    ``a`` tag and of a ``link`` with another ``rel`` (``canonical``, ``icon``) is not.
    """
    found = []
    for tag in _TAG.finditer(html):
        text = tag.group(0)
        name = tag.group(1).lower()
        for attr in _URL_ATTR.finditer(text):
            if name == "link" and attr.group(1).lower() == "href":
                rel = re.search(r"""\brel\s*=\s*["']([^"']*)["']""", text, re.I)
                if not (rel and _LOADING_REL.search(rel.group(1))):
                    continue
            elif attr.group(1).lower() == "href":
                continue
            found.append((name, attr.group(2)))
    return found


# A link of the page text: docutils gives each one the class ``reference``.
_REFERENCE = re.compile(
    r"""<a\b([^>]*\bclass\s*=\s*["'][^"']*\breference\b[^>]*)>(.*?)</a>""",
    re.IGNORECASE | re.DOTALL)
_HREF = re.compile(r"""\bhref\s*=\s*["']([^"']*)["']""", re.IGNORECASE)


def empty_links(html: str) -> list[str]:
    """Return the ``href`` of every link of the page text that shows no text.

    A link shows nothing when its content, without its tags, is blank and it holds no
    image. The links of the theme (navigation icons) are not links of the page text.
    """
    found = []
    for link in _REFERENCE.finditer(html):
        content = link.group(2)
        if re.sub(r"<[^>]*>", "", content).strip() or re.search(r"<img\b", content, re.I):
            continue
        href = _HREF.search(link.group(1))
        found.append(href.group(1) if href else "")
    return found


def root_redirect(target: str) -> str:
    """Return the HTML of a page that sends the reader to ``target``.

    Read the Docs fails a build that has no ``index.html`` at the root of its output, and
    the site's root document is deeper in the tree, so the root holds this page.

    Parameters
    ----------
    target : str
        The URL of the home page, relative to the root of the site.

    Returns
    -------
    str
        The page: a refresh to ``target`` and a link to it, with nothing loaded.
    """
    url = html.escape(target, quote=True)
    return ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            f'<meta http-equiv="refresh" content="0; url={url}">\n'
            '<title>pySUTO documentation</title>\n</head>\n'
            f'<body><p><a href="{url}">pySUTO documentation</a></p></body>\n</html>\n')
