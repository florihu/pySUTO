"""docs_notebook.py
==================
The plain functions behind the tutorial pages of the documentation site
(``docs/site/conf.py`` calls them; ``tests/test_docs_notebook.py`` runs them without
Sphinx).

* ``tutorial_chapters`` lists the notebooks of the tutorial in chapter order.
* ``tutorial_toctree`` and ``download_target`` serve the hooks that build the tutorial's
  section index and each chapter's download link.
* ``with_plotly_script`` puts the site's ``plotly.min.js`` before a page that draws a
  figure.
* ``plotly_to_html`` swaps the Plotly figure of an output for ``text/html`` that draws the
  figure with the site's own ``plotly.min.js``; myst-nb has no renderer for the Plotly
  type and warns on it. The notebook on disk is not changed: the reader below converts the
  text that myst-nb reads.
* ``read_notebook`` is that reader (``nb_custom_formats`` in the configuration).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

PLOTLY_MIME = "application/vnd.plotly.v1+json"
_CHAPTER = re.compile(r"^(\d\d)_[a-z0-9_]+\.ipynb$")


def tutorial_chapters(folder) -> list:
    """Return the file names of the chapters in ``folder``, in chapter order.

    A chapter is ``NN_name.ipynb``. Raises ``ValueError`` when the numbers are not
    ``00``, ``01``, ... without a gap.
    """
    names = sorted(p.name for p in Path(folder).iterdir() if _CHAPTER.match(p.name))
    numbers = [int(_CHAPTER.match(n).group(1)) for n in names]
    if numbers != list(range(len(names))):
        raise ValueError(f"the chapters are not numbered 00.. without a gap: {names}")
    return names


def tutorial_toctree(chapters) -> str:
    """Return the hidden toctree, in MyST, that lists the chapter file names in order."""
    entries = "\n".join(Path(name).stem for name in chapters)
    return f"\n\n```{{toctree}}\n:hidden:\n:maxdepth: 1\n\n{entries}\n```\n"


def download_target(docname: str, folder: str) -> Optional[str]:
    """Return the ``.ipynb`` file name that a chapter page offers for download.

    ``docname`` is a page of the site and ``folder`` the tutorial's docname prefix. The
    index page of the section and every page outside it have no download: ``None``.
    """
    head, _, leaf = docname.rpartition("/")
    if head != folder or not _CHAPTER.match(leaf + ".ipynb"):
        return None
    return leaf + ".ipynb"


def with_plotly_script(body: str, src: str) -> str:
    """Put a ``script`` tag for ``src`` before ``body`` when the page draws a figure."""
    if 'class="pysuto-plotly"' not in body:
        return body
    return f'<script src="{src}"></script>\n' + body


def _figure_html(figure: dict, div_id: str) -> str:
    payload = json.dumps(figure).replace("</", "<\\/")
    return (f'<div id="{div_id}" class="pysuto-plotly" style="width:100%"></div>\n'
            f'<script>window.addEventListener("load", function () {{ '
            f'var fig = {payload}; '
            f'Plotly.newPlot("{div_id}", fig.data, fig.layout || {{}}, '
            f'{{responsive: true}}); }});</script>')


def plotly_to_html(notebook) -> int:
    """Swap the Plotly figure of every output for ``text/html`` that draws it.

    ``notebook`` is a notebook as nested dicts (a ``NotebookNode`` is one). An output
    that has ``text/html`` already keeps it and only loses the Plotly entry. Returns the
    number of outputs changed. The ``div`` ids are ``plotly-<cell>-<output>``, so they
    are unique on a page.
    """
    changed = 0
    for c, cell in enumerate(notebook.get("cells", ())):
        for o, output in enumerate(cell.get("outputs", ())):
            data = output.get("data")
            if not data or PLOTLY_MIME not in data:
                continue
            figure = data.pop(PLOTLY_MIME)
            if "text/html" not in data:
                if isinstance(figure, str):
                    figure = json.loads(figure)
                data["text/html"] = _figure_html(figure, f"plotly-{c}-{o}")
            changed += 1
    return changed


def read_notebook(text: str):
    """Read the text of an ``.ipynb`` file as a notebook that draws its Plotly figures."""
    import nbformat

    notebook = nbformat.reads(text, as_version=4)
    plotly_to_html(notebook)
    return notebook
