"""docs_lite.py
==============
The plain functions behind the browser launch of the documentation site
(``docs/site/conf.py`` calls them; ``tests/test_docs_lite.py`` runs them without Sphinx, a
network or a browser). A chapter opens in JupyterLite, which runs it on Pyodide in the
reader's browser. The site serves all of it from its own files:

* ``lock_closure`` and ``trimmed_lock`` pick the Pyodide packages that the chapters need
  out of the full lock file of a release.
* ``assemble_pyodide`` builds the site's own Pyodide distribution: the release's core,
  the wheels of that closure with their hashes checked, and the trimmed lock file.
* ``lite_notebook`` is the copy of a chapter that JupyterLite opens: an install cell that
  also checks the chapters before it, then the chapter without its stored outputs, then a
  cell that marks the chapter as run. The notebook on disk is not changed.
* ``launch_markup`` is the HTML next to a chapter's title: the button and the run order,
  or the note that says why the chapter cannot run.
* ``lite_config_problems`` and ``lite_tree_problems`` read the built ``jupyter-lite.json``
  files and the built HTML of the app, and name every way in which they would load Pyodide,
  a package or a file from another host.
* ``without_offsite_css`` drops the style sheets that come from another host.
* ``prepare`` runs the steps above on disk and fetches what they need; it is the only
  function that uses the network.
"""
from __future__ import annotations

import copy
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import docs_site

PYODIDE_VERSION = "314.0.8"
PYODIDE_CORE_URL = ("https://github.com/pyodide/pyodide/releases/download/"
                    f"{PYODIDE_VERSION}/pyodide-core-{PYODIDE_VERSION}.tar.bz2")
PYODIDE_CORE_SHA256 = "ff3e5f9d9bc8e98ff30b99515535fc24d375994f47a978c61975d653e162ca37"
PYODIDE_PACKAGE_URL = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"

# The Pyodide packages that pySUTO (``pyproject.toml``), its tutorial chapters and the
# kernel need. The closure over their dependencies is what the site serves.
PYODIDE_ROOTS = ("numpy", "scipy", "pandas", "pyarrow", "clarabel", "pyyaml", "matplotlib",
                 "micropip", "packaging", "ipython", "jedi")

# Pure-Python wheels that Pyodide does not ship and the browser installs from the site's
# own ``pypi/`` folder: the kernel needs ``comm``; pySUTO needs ``openpyxl``. Each has the
# sha256 of its file, which ``pip download --require-hashes`` checks.
EXTRA_WHEELS = (
    ("comm", "0.2.3",
     "c615d91d75f7f04f095b30d1c1711babd43bdc6419c1be9886a85f2f4e489417"),
    ("openpyxl", "3.1.5",
     "5282c12b107bffeef825f4617dc029afaf41d0ea60823bbb665ef3079dc79de2"),
    ("et_xmlfile", "2.0.0",
     "7a91720bc756843502c3b7504c77b8fe44217c85c537d85037f0f536151b2caa"),
)

INSTALL = "%pip install -q pysuto"
FIRST_CHAPTER = "00_world"
RUN_ORDER = "Run the chapters in order, starting at 00."
STAGE5_NOTE = ("In the browser, Stage 5's \u03c3 differs from the stored outputs by up to "
               "about 1e-5 relative; Stage 4 stays within 1e-6.")
KERNEL_PLUGIN = "@jupyterlite/pyodide-kernel-extension:kernel"


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_closure(packages: Mapping[str, Mapping], roots: Iterable[str]) -> list:
    """Return the names of ``roots`` and of everything they depend on, sorted.

    ``packages`` is the ``packages`` table of a Pyodide lock file. A dependency name is
    normalised before the lookup. Raises ``KeyError`` for a name that the table lacks.
    """
    found: set = set()
    todo = [_normal(r) for r in roots]
    while todo:
        name = todo.pop()
        if name in found:
            continue
        if name not in packages:
            raise KeyError(f"{name}: not in the Pyodide lock file")
        found.add(name)
        todo += [_normal(d) for d in packages[name].get("depends", ())]
    return sorted(found)


def trimmed_lock(lock: Mapping, roots: Iterable[str]) -> dict:
    """Return a copy of ``lock`` that holds only the closure of ``roots``."""
    names = lock_closure(lock["packages"], roots)
    out = {k: copy.deepcopy(v) for k, v in lock.items() if k != "packages"}
    out["packages"] = {n: copy.deepcopy(lock["packages"][n]) for n in names}
    return out


def assemble_pyodide(core_dir, dest, roots: Iterable[str],
                     fetch: Callable[[str], bytes]) -> None:
    """Build the site's Pyodide distribution in ``dest``, replacing what is there.

    ``core_dir`` holds an unpacked release core (its ``pyodide-lock.json`` lists every
    package of the release). ``fetch(file_name)`` returns the bytes of one package file.
    Raises ``ValueError`` for a file whose sha256 differs from the lock file's.
    """
    core_dir, dest = Path(core_dir), Path(dest)
    lock = json.loads((core_dir / "pyodide-lock.json").read_text(encoding="utf-8"))
    trimmed = trimmed_lock(lock, roots)
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(core_dir, dest)
    for package in trimmed["packages"].values():
        data = fetch(package["file_name"])
        if hashlib.sha256(data).hexdigest() != package["sha256"]:
            raise ValueError(f"{package['file_name']}: sha256 differs from the lock file")
        (dest / package["file_name"]).write_bytes(data)
    (dest / "pyodide-lock.json").write_text(json.dumps(trimmed), encoding="utf-8")


def extra_requirements() -> str:
    """Return the requirements file text that pins ``EXTRA_WHEELS`` with their hashes."""
    return "".join(f"{name}=={version} --hash=sha256:{digest}\n"
                   for name, version, digest in EXTRA_WHEELS)


def _marker(chapter: str) -> str:
    return f".done_{Path(chapter).stem}"


def _install_cell(chapter: str, required: Sequence[str]) -> str:
    """The source of the first cell: install, then stop if an earlier chapter is missing."""
    names = [Path(c).stem for c in required]
    return (
        f"{INSTALL}\n"
        "import pathlib as _pl\n"
        f"_missing = [n for n in {names!r}\n"
        "            if not _pl.Path('runs', '.done_' + n).exists()]\n"
        "if _missing:\n"
        "    raise RuntimeError(f'Run chapter {_missing[0]} first. "
        "The chapters build on each other: run them in order, "
        f"starting at {FIRST_CHAPTER}.')\n"
        "del _pl, _missing")


def _mark_cell(chapter: str) -> str:
    return ("import pathlib as _pl\n"
            "_pl.Path('runs').mkdir(exist_ok=True)\n"
            f"_pl.Path('runs', {_marker(chapter)!r}).touch()\n"
            "del _pl")


def _code_cell(source: str, cell_id: str, minor: int) -> dict:
    cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": source}
    if minor >= 5:
        cell["id"] = cell_id
    return cell


def lite_notebook(notebook: Mapping, chapter: str, required: Sequence[str] = ()) -> dict:
    """Return the copy of ``chapter`` that JupyterLite opens.

    The copy starts with the cell that installs pySUTO from the site's own wheel and
    raises a ``RuntimeError`` that names the first of ``required`` (the chapters that must
    run before this one) that has not run. It ends with the cell that marks ``chapter`` as
    run. Its code cells have no stored output and no execution count. ``notebook`` is not
    changed.
    """
    out = copy.deepcopy(dict(notebook))
    for cell in out.get("cells", ()):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    minor = out.get("nbformat_minor", 0)
    out["cells"] = ([_code_cell(_install_cell(chapter, required), "pysuto-install", minor)]
                    + list(out.get("cells", ()))
                    + [_code_cell(_mark_cell(chapter), "pysuto-done", minor)])
    return out


def lite_target(chapter: str) -> str:
    """Return the path, from the JupyterLite folder, that opens ``chapter``."""
    return f"notebooks/index.html?path={chapter}"


def launch_markup(chapter: str, unavailable: Mapping[str, str], depth: int,
                  folder: str = "lite") -> str:
    """Return the HTML that goes under the title of the page of ``chapter``.

    A chapter of ``unavailable`` (name to reason) gets a note that gives the reason and no
    button. Any other chapter gets the button, the run order and the Stage 5 note.
    ``depth`` is the number of folders between the page and the site root.
    """
    if chapter in unavailable:
        reason = html.escape(unavailable[chapter])
        return ('<div class="admonition note"><p class="admonition-title">Note</p>'
                f"<p>This chapter does not run in the browser. {reason}</p></div>")
    href = "../" * depth + f"{folder}/{lite_target(chapter)}"
    return (f'<p><a class="reference external" href="{html.escape(href)}" target="_blank" '
            f'rel="noopener">Run in the browser</a></p>'
            f"<p>{html.escape(RUN_ORDER)} {html.escape(STAGE5_NOTE)}</p>")


def _offsite_strings(value, where: str = "") -> list:
    """Return ``(path, text)`` for every string in a JSON value that is an absolute URL."""
    found = []
    if isinstance(value, str):
        if re.match(r"(?:[a-z][a-z0-9+.-]*:)?//", value, re.I):
            found.append((where, value))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            found += _offsite_strings(item, f"{where}/{key}")
    elif isinstance(value, (list, tuple)):
        for k, item in enumerate(value):
            found += _offsite_strings(item, f"{where}[{k}]")
    return found


def lite_config_problems(config: Mapping, root: bool = True) -> list:
    """Return what a built ``jupyter-lite.json`` loads from outside the site, as text.

    The kernel must load Pyodide from a path of the site, and it must not fall back to
    PyPI for a package that the site's own ``pypi/`` folder lacks. The settings must be
    there in the root file (``root``); a file of an app may omit them but not contradict
    them. Any string that is an absolute URL is a problem, in any key.
    """
    settings = (config.get("jupyter-config-data", {})
                .get("litePluginSettings", {}).get(KERNEL_PLUGIN, {}))
    problems = []
    url = settings.get("pyodideUrl")
    if url is not None or root:
        if not (isinstance(url, str) and url.startswith("./")):
            problems.append(f"pyodideUrl is {url!r}, not a path of the site")
    fallback = settings.get("disablePyPIFallback")
    if fallback is not True and (fallback is not None or root):
        problems.append("disablePyPIFallback is not true: "
                        "a missing package loads from PyPI")
    problems += [f"{where} is {text!r}, a URL of another host"
                 for where, text in _offsite_strings(config)]
    return problems


def lite_tree_problems(folder) -> list:
    """Return what the built JupyterLite folder loads from outside the site, as text.

    It reads the ``jupyter-lite.json`` of the folder (it must exist) and of every app, and
    the scripts, style sheets and other files that the HTML pages of the app load.
    """
    folder = Path(folder)
    problems = []
    if not (folder / "jupyter-lite.json").is_file():
        return [f"{folder / 'jupyter-lite.json'} is missing"]
    for path, _dirs, names in os.walk(folder):
        for name in sorted(names):
            file = Path(path) / name
            rel = file.relative_to(folder).as_posix()
            if name == "jupyter-lite.json":
                config = json.loads(file.read_text(encoding="utf-8"))
                problems += [f"{rel}: {p}"
                             for p in lite_config_problems(config, root=rel == name)]
            elif name.endswith(".html"):
                problems += [f"{rel}: <{tag}> {url}" for tag, url
                             in docs_site.external_loads(file.read_text(encoding="utf-8"))]
    return problems


def without_offsite_css(css_files: Iterable) -> list:
    """Return the style sheets of ``css_files`` that are files of the site.

    An item has a ``filename``; an absolute URL is a file of another host. Sphinx has no
    call that removes a style sheet that an extension added, so the page context is the
    place that filters (``html-page-context``).
    """
    return [css for css in css_files
            if not re.match(r"(?:[a-z][a-z0-9+.-]*:)?//", css.filename, re.I)]


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def prepare(lite_dir, repo_root, contents_dir, chapters: Sequence[str],
            tutorial_dir) -> None:
    """Fill the JupyterLite folder ``lite_dir`` with what the browser needs; it fetches.

    * ``static/pyodide/``: the distribution of ``assemble_pyodide`` (a pinned core and
      the packages of ``PYODIDE_ROOTS``).
    * ``pypi/``: the wheel of the checkout, built here, so the browser installs the code
      of the site's own commit, and the pinned ``EXTRA_WHEELS``.
    * ``contents_dir``: the ``lite_notebook`` of each of ``chapters``, in order; each
      requires the ones before it.
    """
    lite_dir, contents_dir = Path(lite_dir), Path(contents_dir)
    with tempfile.TemporaryDirectory() as tmp:
        core = Path(tmp) / "core.tar.bz2"
        data = _download(PYODIDE_CORE_URL)
        if hashlib.sha256(data).hexdigest() != PYODIDE_CORE_SHA256:
            raise ValueError("the Pyodide core archive differs from its pinned sha256")
        core.write_bytes(data)
        with tarfile.open(core) as archive:
            archive.extractall(tmp, filter="data")
        assemble_pyodide(Path(tmp) / "pyodide", lite_dir / "static" / "pyodide",
                         PYODIDE_ROOTS, lambda name: _download(PYODIDE_PACKAGE_URL + name))

    wheels = lite_dir / "pypi"
    shutil.rmtree(wheels, ignore_errors=True)
    wheels.mkdir(parents=True)
    pip = [sys.executable, "-m", "pip"]
    subprocess.run([*pip, "wheel", "--no-deps", "--quiet", "-w", str(wheels),
                    str(repo_root)], check=True)
    requirements = wheels.parent / "extra-requirements.txt"
    requirements.write_text(extra_requirements(), encoding="utf-8")
    subprocess.run([*pip, "download", "--no-deps", "--only-binary", ":all:",
                    "--require-hashes", "--quiet", "-d", str(wheels), "-r",
                    str(requirements)], check=True)

    shutil.rmtree(contents_dir, ignore_errors=True)
    contents_dir.mkdir(parents=True)
    for k, chapter in enumerate(chapters):
        notebook = json.loads((Path(tutorial_dir) / chapter).read_text(encoding="utf-8"))
        copy_ = lite_notebook(notebook, chapter, chapters[:k])
        (contents_dir / chapter).write_text(json.dumps(copy_, indent=1), encoding="utf-8")
