"""test_docs_site.py
===================
``tools/docs_site.py``, the two plain functions the Sphinx site (``docs/site/``) calls:
the link rewrite sends a relative link to a page or to GitHub at the build's ref, and the
scope check fails a method page that names a term of the application. Neither needs
Sphinx.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import docs_site as D  # noqa: E402

PAGES = {"README.md": "docs/site/index", "docs/architecture.md": "docs/architecture",
         "GLOSSARY.md": "GLOSSARY"}
REPO = "https://github.com/florihu/pySUTO"


def _link(href, source="README.md"):
    return D.resolve_link(href, source, PAGES, REPO, "v1.2.3")


class TestResolveLink:
    def test_page_link_resolves_to_the_page(self):
        assert _link("docs/architecture.md") == D.Link("page", "docs/architecture", "")

    def test_page_link_keeps_its_anchor(self):
        assert _link("docs/architecture.md#references") == D.Link(
            "page", "docs/architecture", "references")

    def test_link_is_relative_to_the_file_it_stands_in(self):
        assert _link("../GLOSSARY.md#node", "docs/architecture.md") == D.Link(
            "page", "GLOSSARY", "node")

    def test_other_file_goes_to_github_at_the_ref(self):
        assert _link("src/pysuto/acc.py") == D.Link(
            "external", f"{REPO}/blob/v1.2.3/src/pysuto/acc.py", "")

    def test_folder_goes_to_github_tree(self):
        assert _link("scripts/").target == f"{REPO}/tree/v1.2.3/scripts"

    def test_github_link_keeps_its_anchor(self):
        assert _link("docs/adr/0005-x.md#status").target == (
            f"{REPO}/blob/v1.2.3/docs/adr/0005-x.md#status")

    def test_same_page_anchor_is_left_alone(self):
        assert _link("#install") == D.Link("anchor", "", "install")

    def test_absolute_url_is_left_alone(self):
        assert _link("https://pypi.org/project/pysuto/") == D.Link(
            "external", "https://pypi.org/project/pysuto/", "")

    def test_link_out_of_the_repository_raises(self):
        with pytest.raises(ValueError):
            _link("../../etc/passwd")


TRACKED = D.tracked_paths(["README.md", "src/pysuto/acc.py", "scripts/a/b.py"])


def _checked(href, source="README.md"):
    return D.resolve_link(href, source, PAGES, REPO, "v1.2.3", TRACKED)


class TestTrackedCheck:
    def test_tracked_file_goes_to_github(self):
        assert _checked("src/pysuto/acc.py").kind == "external"

    def test_folder_with_a_tracked_file_under_it_goes_to_github(self):
        assert _checked("scripts/").target == f"{REPO}/tree/v1.2.3/scripts"
        assert _checked("scripts/a/").kind == "external"

    def test_missing_file_raises(self):
        with pytest.raises(ValueError, match="not a tracked file"):
            _checked("nope.md")

    def test_untracked_folder_raises(self):
        with pytest.raises(ValueError, match="not a tracked file"):
            _checked("data/")

    def test_page_link_needs_no_tracked_entry(self):
        assert _checked("docs/architecture.md").kind == "page"

    def test_no_tracked_set_skips_the_check(self):
        assert _link("nope.md").kind == "external"


COPPER_TEXT = "The BACI and ICSG feeds are built by copper_feed."


class TestScope:
    def test_page_naming_icsg_fails(self):
        found = D.scope_violations({"docs/site/index": "The ICSG yearbook."},
                                   excluded=())
        assert [(p, t) for p, t, _ in found] == [("docs/site/index", "icsg")]

    def test_every_term_is_found(self):
        terms = {t for _, t, _ in D.scope_violations({"p": COPPER_TEXT}, excluded=())}
        assert {"baci", "icsg", "copper"} <= terms

    def test_excluded_page_passes(self):
        found = D.scope_violations({"docs/workflow": COPPER_TEXT},
                                   excluded=("docs/workflow",))
        assert found == []

    def test_exclusion_names_one_page_only(self):
        pages = {"docs/workflow": COPPER_TEXT, "docs/site/index": COPPER_TEXT}
        found = D.scope_violations(pages, excluded=("docs/workflow",))
        assert {p for p, _, _ in found} == {"docs/site/index"}

    def test_allowed_phrase_passes_on_its_page(self):
        text = "A real case: [the copper application](scripts/)."
        allowed = {"home": ("the copper application",)}
        assert D.scope_violations({"home": text}, excluded=(), allowed=allowed) == []

    def test_allowed_phrase_is_a_violation_on_another_page(self):
        text = "A real case: [the copper application](scripts/)."
        allowed = {"home": ("the copper application",)}
        found = D.scope_violations({"method": text}, excluded=(), allowed=allowed)
        assert [(p, t) for p, t, _ in found] == [("method", "copper")]

    def test_allowed_phrase_does_not_hide_another_mention(self):
        text = "the copper application and copper again"
        allowed = {"p": ("the copper application",)}
        found = D.scope_violations({"p": text}, excluded=(), allowed=allowed)
        assert [t for _, t, _ in found] == ["copper"]

    def test_term_inside_a_longer_word_is_no_hit(self):
        text = "Bacillus, copperplate, subaci and crude oresome."
        assert D.scope_violations({"p": text}, excluded=()) == []

    def test_term_is_found_in_any_case_and_beside_punctuation(self):
        found = D.scope_violations({"p": "(Baci), COPPER_feed; crude ore."}, excluded=())
        assert [t for _, t, _ in found] == ["baci", "copper", "crude ore"]

    def test_clean_page_passes(self):
        assert D.scope_violations({"p": "One QP per period, solved with Clarabel."},
                                  excluded=()) == []

    def test_violation_reports_its_line(self):
        found = D.scope_violations({"p": "clean\nclean\nnames Copper here"}, excluded=())
        assert found == [("p", "copper", 3)]


class TestExternalLoads:
    def test_a_script_from_another_host_is_a_load(self):
        html = '<script defer src="https://cdn.example.org/m.js"></script>'
        assert D.external_loads(html) == [("script", "https://cdn.example.org/m.js")]

    def test_a_stylesheet_and_a_protocol_relative_image_are_loads(self):
        html = ('<link rel="stylesheet" href="//fonts.example.org/a.css">'
                '<img src="//img.example.org/a.png">')
        assert [t for t, _ in D.external_loads(html)] == ["link", "img"]

    def test_a_link_to_another_host_is_not_a_load(self):
        html = ('<a href="https://github.com/x">x</a>'
                '<link rel="canonical" href="https://example.org/p">'
                '<link rel="icon" href="https://example.org/i.png">')
        assert D.external_loads(html) == []

    def test_a_file_of_the_site_is_not_a_load(self):
        html = '<script src="../_static/plotly.min.js"></script><img src="a.png">'
        assert D.external_loads(html) == []

    def test_a_url_in_the_text_of_a_script_is_not_a_load(self):
        assert D.external_loads('<script>var u = "https://plot.ly";</script>') == []


class TestEmptyLinks:
    def test_a_page_link_without_text_is_found(self):
        html = ('The list is in <a class="reference internal" href="README.html">'
                '<span class="std std-doc"></span></a>.')
        assert D.empty_links(html) == ["README.html"]

    def test_an_external_link_without_text_is_found(self):
        assert D.empty_links('<a class="reference external" href="https://x.org/a"> </a>'
                             ) == ["https://x.org/a"]

    def test_a_link_with_text_passes(self):
        html = ('<a class="reference internal" href="README.html">'
                '<span class="std std-doc">tutorial/README.md</span></a>')
        assert D.empty_links(html) == []

    def test_a_link_that_holds_an_image_passes(self):
        html = '<a class="reference external" href="https://x.org"><img src="b.svg"></a>'
        assert D.empty_links(html) == []

    def test_a_theme_link_that_is_no_reference_passes(self):
        html = '<a class="nav-link" href="https://github.com/x"><i class="fa"></i></a>'
        assert D.empty_links(html) == []


class TestRootRedirect:
    def test_the_page_refreshes_to_the_target_and_links_it(self):
        page = D.root_redirect("docs/site/index.html")
        assert '<meta http-equiv="refresh" content="0; url=docs/site/index.html">' in page
        assert '<a href="docs/site/index.html">' in page

    def test_the_page_loads_nothing_from_another_host(self):
        assert D.external_loads(D.root_redirect("docs/site/index.html")) == []

    def test_the_target_is_escaped(self):
        page = D.root_redirect('a.html?x=1&y="2"')
        assert 'content="0; url=a.html?x=1&amp;y=&quot;2&quot;"' in page
