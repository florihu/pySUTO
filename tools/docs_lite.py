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
* ``lite_notebook`` is the copy of a chapter that JupyterLite opens: an install cell, then
  the chapter without its stored outputs. The notebook on disk is not changed.
* ``lite_config_problems`` reads the built ``jupyter-lite.json`` and names every way in
  which it would load Pyodide or a package from another host.
* ``prepare`` runs the steps above on disk and fetches what they need; it is the only
  function that uses the network.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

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
# own ``pypi/`` folder: the kernel needs ``comm``; pySUTO needs ``openpyxl``.
EXTRA_WHEELS = ("comm==0.2.3", "openpyxl==3.1.5", "et_xmlfile==2.0.0")

INSTALL_CELL = "%pip install -q pysuto"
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


def lite_notebook(notebook: Mapping) -> dict:
    """Return the copy of a chapter that JupyterLite opens.

    The copy starts with the cell that installs pySUTO from the site's own wheel, and its
    code cells have no stored output and no execution count. ``notebook`` is not changed.
    """
    out = copy.deepcopy(dict(notebook))
    for cell in out.get("cells", ()):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    install = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
               "source": INSTALL_CELL}
    if out.get("nbformat_minor", 0) >= 5:
        install["id"] = "pysuto-install"
    out["cells"] = [install] + list(out.get("cells", ()))
    return out


def lite_target(chapter: str) -> str:
    """Return the path, from the JupyterLite folder, that opens ``chapter``."""
    return f"notebooks/index.html?path={chapter}"


def lite_config_problems(config: Mapping) -> list:
    """Return what a built ``jupyter-lite.json`` loads from outside the site, as text.

    The kernel must load Pyodide from a path of the site, and it must not fall back to
    PyPI for a package that the site's own ``pypi/`` folder lacks.
    """
    settings = (config.get("jupyter-config-data", {})
                .get("litePluginSettings", {}).get(KERNEL_PLUGIN, {}))
    problems = []
    url = settings.get("pyodideUrl")
    if not (isinstance(url, str) and url.startswith("./")):
        problems.append(f"pyodideUrl is {url!r}, not a path of the site")
    if settings.get("disablePyPIFallback") is not True:
        problems.append("disablePyPIFallback is not true: a missing package loads from PyPI")
    return problems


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
    * ``contents_dir``: the ``lite_notebook`` of each of ``chapters``.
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
    subprocess.run([*pip, "download", "--no-deps", "--only-binary", ":all:", "--quiet",
                    "-d", str(wheels), *EXTRA_WHEELS], check=True)

    shutil.rmtree(contents_dir, ignore_errors=True)
    contents_dir.mkdir(parents=True)
    for chapter in chapters:
        notebook = json.loads((Path(tutorial_dir) / chapter).read_text(encoding="utf-8"))
        (contents_dir / chapter).write_text(json.dumps(lite_notebook(notebook), indent=1),
                                            encoding="utf-8")
