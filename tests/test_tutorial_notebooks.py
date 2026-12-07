"""test_tutorial_notebooks.py
===========================
The shipped tutorial notebooks (``src/pysuto/tutorial/00..10``) obey the style sheet's
hard rules (#60, #191). The check is static: it reads each notebook's JSON and executes
nothing; the executed outputs are the business of ``tools/refresh_tutorial.py`` (#188).
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

import pysuto.tutorial

TUTORIAL = Path(pysuto.tutorial.__file__).resolve().parent
NOTEBOOKS = sorted(TUTORIAL.glob("[0-9][0-9]_*.ipynb"))
MAX_BODY = 5                                       # lines of a function body
ANSWER_HOOKS = ("truth", "reveal")                 # the answer key, from chapter 07 on
# No shipped cell source or output holds "/tmp/" (checked on 2026-11-18), so it cannot
# false-positive on prose; ``tools/refresh_tutorial.py`` rewrites temp paths.
HOME_OR_TEMP = re.compile(r"/home/|/Users/|/tmp/|/var/folders/|[A-Za-z]:\\+Users")
EXERCISE = re.compile(r"\*\*Exercise \d+\.\d+\*\*")
LOG_LINE = re.compile(r"\| (?:INFO|DEBUG) \|")            # a library log line in an output
LABEL_CONCAT = re.compile(r'\+ "\|"|"\|" \+|\}\|\{')       # a hand-built edge label
PLOT_ID = re.compile(r"[\"']([A-Z]{2}-[A-Z]-\d+[a-z]?)[\"']")
PLOTLY_MIME = "application/vnd.plotly.v1+json"
# The chapters written to the conventions of ``docs/agents/tutorial-style.md`` (#205);
# each chapter joins this set as it is converted, and the set ends as all eleven.
CONVERTED = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
GOALS = re.compile(r"After this chapter you can")
TIME_ESTIMATE = re.compile(r"\bAbout \d+ minutes?\b")
OPENS_ON_STAGE = re.compile(r"^(Stage \d+|Chapter \d+) takes")
LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]*)\)")
ADR_NUMBER = r"\bADRs?\s*\d+"                                 # ADR 0019, ADR19, ADRs 5
RUN_ID = r"\b(?:opt|const|imp|feed|uncprop|psut|sweep)_\d{8}_\d{6}_[0-9a-f]{8}"
ISSUE = r"(?:^|[\s(\[])#\d{1,4}\b(?![0-9A-Fa-f])"           # #123, never a hex colour
BARE_REFERENCE = re.compile("|".join((ADR_NUMBER, RUN_ID, ISSUE)), re.MULTILINE)
ASSUMPTION_LABEL = re.compile(r"\bA(?:[1-9]|1[0-2])\b")   # the manuscript's A1-B3 own it
REPO_URL = "https://github.com/florihu/pySUTO/"


def _source(cell: dict) -> str:
    src = cell["source"]
    return src if isinstance(src, str) else "".join(src)


def _code(cell: dict):
    """The cell's Python as a tree, or ``None`` when it holds only magic."""
    lines = _source(cell).splitlines()
    lines = [("" if ln.lstrip().startswith(("%", "!")) else ln) for ln in lines]
    text = "\n".join(lines)
    return ast.parse(text) if text.strip() else None


def _calls(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            yield f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")


def _out(cell: dict) -> str:
    parts = []
    for o in cell.get("outputs", []):
        text = o.get("text") or o.get("data", {}).get("text/plain", "")
        parts.append(text if isinstance(text, str) else "".join(text))
    return "\n".join(parts)


def _breadcrumb(text: str) -> bool:
    """A line of six items joined by arrows, exactly one of them in bold."""
    return any(ln.count("→") >= 5 and len(re.findall(r"\*\*[^*]+\*\*", ln)) == 1
               for ln in text.splitlines())


def _first_prose(text: str) -> str:
    """The first line after the title that is no list, quote or header part."""
    for ln in text.splitlines()[1:]:
        if (ln.strip() and not ln.startswith(("*", "-", ">", "#")) and "→" not in ln
                and not TIME_ESTIMATE.search(ln)):
            return ln
    return ""


def _outside_boxes(text: str) -> str:
    """``text`` without its "Going deeper" boxes and without links: a link is the one
    reference that the main text may carry."""
    text = re.sub(r"<details><summary>Going deeper.*?</details>", "", text,
                  flags=re.DOTALL)
    return LINK.sub("", text)


def _is_skeleton(tree) -> bool:
    """Whether a cell assigns ``...`` (or a tuple of them) to the reader's names."""
    for node in ast.walk(tree) if tree is not None else []:
        if isinstance(node, ast.Assign):
            items = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
            if all(isinstance(x, ast.Constant) and x.value is ... for x in items):
                return True
    return False


def convention_violations(cells: list) -> list:
    """The rules of ``docs/agents/tutorial-style.md`` that a converted chapter breaks."""
    found = []
    head = _source(cells[0])
    if not GOALS.search(head):
        found.append("header: no learning goals ('After this chapter you can')")
    if not TIME_ESTIMATE.search(head):
        found.append("header: no time estimate ('About N minutes')")
    if not _breadcrumb(head):
        found.append("header: no breadcrumb (six items, arrows, one in bold)")
    if OPENS_ON_STAGE.match(_first_prose(head)):
        found.append("header: the first sentence is not plain language")
    for i, cell in enumerate(cells):
        text = _source(cell)
        if cell["cell_type"] == "code":
            if re.search(r"\bsolution\(", text):
                found.append(f"cell {i}: a code cell prints the solution")
            continue
        main_text = _outside_boxes(text)
        for hit in BARE_REFERENCE.finditer(main_text):
            found.append(f"cell {i}: {hit.group().strip()!r} outside a 'Going deeper' "
                         f"box")
        for hit in ASSUMPTION_LABEL.findall(main_text):
            found.append(f"cell {i}: the label {hit!r}; write 'assumption N' as the "
                         f"README does")
        for _, url in LINK.findall(text):
            if url.startswith(REPO_URL) and not re.match(
                    re.escape(REPO_URL) + r"(blob|tree)/main/", url):
                found.append(f"cell {i}: link {url} does not point to main")
        if "Cover the next cell" in text:
            found.append(f"cell {i}: the old exercise form ('Cover the next cell')")
        if EXERCISE.search(text):
            run = []
            for nxt in cells[i + 1:]:
                if nxt["cell_type"] != "code":
                    break
                run.append(nxt)
            if not any(_is_skeleton(_code(c)) for c in run):
                found.append(f"cell {i}: the exercise has no skeleton (answer = ...)")
            if run and "not attempted" not in _out(run[-1]):
                found.append(f"cell {i}: the shipped check output is not 'not attempted'")
    return found


def violations(path: Path, chapter: int | None = None) -> list:
    """Every style-sheet rule the notebook at ``path`` breaks, one string each;
    ``chapter`` defaults to the file name's two-digit prefix."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    chapter = int(path.name[:2]) if chapter is None else chapter
    found = []
    spec = nb["metadata"].get("kernelspec", {})
    if spec.get("name") != "python3":
        found.append(f"kernelspec is {spec.get('name')!r}, not 'python3'")
    cells = nb["cells"]
    for i, cell in enumerate(cells):
        text = _source(cell)
        if "HOOK NEEDED" in text:
            found.append(f"cell {i}: HOOK NEEDED")
        blobs = [text] + [json.dumps(o) for o in cell.get("outputs", [])]
        if any(HOME_OR_TEMP.search(b) for b in blobs):
            found.append(f"cell {i}: a home or temp path in the source or an output")
        if any(LOG_LINE.search(b) for b in blobs[1:]):
            found.append(f"cell {i}: a library log line in an output")
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                found.append(f"cell {i}: an error output ({out.get('ename')})")
        if cell["cell_type"] != "code":
            continue
        tree = _code(cell)
        if tree is None:
            continue
        for node in ast.walk(tree):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any(m == "scripts" or m.startswith("scripts.") for m in mods):
                found.append(f"cell {i}: imports from scripts/")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = node.body
                doc = body[0].value if isinstance(body[0], ast.Expr) else None
                if isinstance(doc, ast.Constant) and isinstance(doc.value, str):
                    body = body[1:]                 # the docstring is not body
                if body:
                    n = body[-1].end_lineno - body[0].lineno + 1
                    if n > MAX_BODY:
                        found.append(f"cell {i}: {node.name} has a {n}-line body")
        if PLOTLY_MIME in _source(cell):
            found.append(f"cell {i}: a raw Plotly mime dict; show the figure itself")
        if 2 <= chapter <= 5 and LABEL_CONCAT.search(_source(cell)):
            found.append(f"cell {i}: a hand-built edge label; use acc.edge_labels()")
        if chapter < 7 and any(c in ANSWER_HOOKS for c in _calls(tree)):
            found.append(f"cell {i}: calls the answer key before chapter 07")
    prose = " ".join(_source(c) for c in cells if c["cell_type"] == "markdown")
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code" and "plot_ids" in _source(cell):
            for pid in PLOT_ID.findall(_source(cell)):
                if pid not in prose:
                    found.append(f"cell {i}: plot id {pid} is not named in the prose")
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "markdown" and EXERCISE.search(_source(cell)):
            run = []                        # the code cells up to the next markdown cell
            for nxt in cells[i + 1:]:
                if nxt["cell_type"] != "code":
                    break
                run.append(nxt)
            tree = _code(run[-1]) if run else None
            last = tree.body[-1] if tree is not None and tree.body else None
            names = list(_calls(last)) if last is not None else []
            if not any(n.startswith("check_") for n in names):
                found.append(f"cell {i}: the exercise ends in no check_* call")
    if chapter in CONVERTED:
        found += convention_violations(cells)
    return found


def test_the_eleven_notebooks_are_found():
    assert [p.name[:2] for p in NOTEBOOKS] == [f"{n:02d}" for n in range(11)]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_a_shipped_notebook_obeys_the_style_sheet(path):
    assert violations(path) == []


def _planted(tmp_path, chapter_file: str, source: str, name: str = "00_planted.ipynb"):
    nb = json.loads((TUTORIAL / chapter_file).read_text(encoding="utf-8"))
    nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None,
                        "outputs": [], "source": source})
    out = tmp_path / name
    out.write_text(json.dumps(nb), encoding="utf-8")
    return out


def test_reveal_in_chapter_03_fails(tmp_path):
    path = _planted(tmp_path, "03_constraints.ipynb", "toy_world.reveal(RUNS)",
                    "03_planted.ipynb")
    assert any("answer key" in v for v in violations(path))
    assert violations(_planted(tmp_path, "07_scoreboard.ipynb", "toy_world.reveal(RUNS)",
                               "07_planted.ipynb")) == []


def test_a_home_path_fails(tmp_path):
    path = _planted(tmp_path, "00_world.ipynb", "print('/home/someone/runs')")
    assert any("home or temp path" in v for v in violations(path))


def test_a_long_function_and_a_scripts_import_fail(tmp_path):
    body = "def f(x):\n" + "".join(f"    x = x + {k}\n" for k in range(6))
    path = _planted(tmp_path, "00_world.ipynb", body + "    return x")
    assert any("body" in v for v in violations(path))
    assert any("scripts/" in v for v in violations(
        _planted(tmp_path, "00_world.ipynb", "from scripts import acc")))


@pytest.mark.parametrize("text", ["/home/ann/x", "/Users/ann/x", "/tmp/run1",
                                  "C:\\Users\\ann\\x", "C:\\\\Users\\\\ann"])
def test_every_machine_path_form_is_found(text):
    assert HOME_OR_TEMP.search(text)


def _edited(tmp_path, chapter_file: str, edit):
    nb = json.loads((TUTORIAL / chapter_file).read_text(encoding="utf-8"))
    edit(nb)
    out = tmp_path / "00_edited.ipynb"
    out.write_text(json.dumps(nb), encoding="utf-8")
    return out


def test_an_error_output_a_hook_marker_or_another_kernel_fails(tmp_path):
    def error(nb):
        cell = next(c for c in nb["cells"] if c["cell_type"] == "code")
        cell["outputs"] = [{"output_type": "error", "ename": "KeyError", "evalue": "x",
                            "traceback": []}]

    def hook(nb):
        nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None,
                            "outputs": [], "source": "# HOOK NEEDED: f() -> x"})

    def kernel(nb):
        nb["metadata"]["kernelspec"]["name"] = "pysuto"

    for edit, word in ((error, "error output"), (hook, "HOOK NEEDED"),
                       (kernel, "kernelspec")):
        found = violations(_edited(tmp_path, "00_world.ipynb", edit))
        assert any(word in v for v in found), (word, found)


def test_an_exercise_that_ends_in_no_check_call_fails(tmp_path):
    def edit(nb):
        i = next(i for i, c in enumerate(nb["cells"])
                 if c["cell_type"] == "markdown" and EXERCISE.search(_source(c)))
        j = next(j for j in range(i + 1, len(nb["cells"]))
                 if nb["cells"][j]["cell_type"] == "code")
        nb["cells"][j]["source"] = "answer = 1"
        for k in range(j + 1, len(nb["cells"])):
            if nb["cells"][k]["cell_type"] != "code":
                break
            nb["cells"][k]["source"] = "answer = 1"

    found = violations(_edited(tmp_path, "03_constraints.ipynb", edit))
    assert any("no check_*" in v for v in found)


def test_a_log_line_a_label_concatenation_and_a_plotly_dict_fail(tmp_path):
    def log(nb):
        cell = next(c for c in nb["cells"] if c["cell_type"] == "code")
        cell["outputs"] = [{"output_type": "stream", "name": "stdout",
                            "text": "2026-11-18 10:06:45,921 | pysuto.x | INFO | hello\n"}]

    found = violations(_edited(tmp_path, "00_world.ipynb", log))
    assert any("library log line" in v for v in found), found
    path = _planted(tmp_path, "03_constraints.ipynb",
                    'em["edge"] = em["from_sector"] + "|" + em["from_region"]',
                    "03_planted.ipynb")
    assert any("edge label" in v for v in violations(path))
    path = _planted(tmp_path, "06_psut_piot.ipynb",
                    'display({"application/vnd.plotly.v1+json": {}}, raw=True)',
                    "06_planted.ipynb")
    assert any("Plotly" in v for v in violations(path))


def test_a_plot_id_the_prose_never_names_fails(tmp_path):
    path = _planted(tmp_path, "04_solver.ipynb", 'diag.plot(plot_ids=["SD-R-99"])',
                    "04_planted.ipynb")
    assert any("SD-R-99" in v for v in violations(path))


# Numbers the prose states that nothing else guards: (notebook, the prose that states
# it, a pattern its executed outputs must match). The prose is checked too, so a
# reworded sentence cannot leave a stale row here.
PROSE_NUMBERS = [
    ("01_datafeed", "13 fan-in edges", r"bureau\s+73\s+13\b"),
    ("01_datafeed", "All 86 rows matched", r"Rows matched\s+:\s+86\b"),
    ("08_break_it", "about 590 times smaller", r"÷587\b"),
]


@pytest.mark.parametrize("name, phrase, pattern", PROSE_NUMBERS,
                         ids=[f"{n[:2]} {p}" for n, p, _ in PROSE_NUMBERS])
def test_a_prose_number_is_found_in_the_outputs_of_its_notebook(name, phrase, pattern):
    nb = json.loads((TUTORIAL / f"{name}.ipynb").read_text(encoding="utf-8"))
    prose = " ".join(_source(c) for c in nb["cells"] if c["cell_type"] == "markdown")
    outputs = "\n".join(_out(c) for c in nb["cells"] if c["cell_type"] == "code")
    assert phrase in prose
    assert re.search(pattern, outputs), (name, pattern)


def _convention_edit(tmp_path, edit):
    return violations(_edited(tmp_path, "00_world.ipynb", edit), chapter=0)


def test_a_converted_chapter_missing_a_header_part_fails(tmp_path):
    def cut(pattern):
        def edit(nb):
            nb["cells"][0]["source"] = re.sub(pattern, "", _source(nb["cells"][0]))
        return edit

    for pattern, word in ((r"After this chapter you can", "learning goals"),
                          (r"About \d+ minutes", "time estimate"),
                          (r"→", "breadcrumb")):
        found = _convention_edit(tmp_path, cut(pattern))
        assert any(word in v for v in found), (word, found)

    def opener(nb):
        text = _source(nb["cells"][0])
        nb["cells"][0]["source"] = text.replace(_first_prose(text),
                                                "Stage 3 takes the prior.")

    assert any("plain language" in v for v in _convention_edit(tmp_path, opener))


def _with_cell(text):
    def edit(nb):
        nb["cells"].insert(1, {"cell_type": "markdown", "metadata": {}, "source": text})
    return edit


MAIN = "https://github.com/florihu/pySUTO/blob/main/docs/adr/0019.md"


@pytest.mark.parametrize("text", ["The rule is ADR 0019.", "The rule is ADR0019.",
                                  "The rule is ADR 19.",
                                  "Run opt_20261201_123946_7fe497fc.",
                                  "See #123.", "(#123)",
                                  "<details><summary>Going deeper: x</summary>\nok\n"
                                  "</details>\n\nBut ADR 0019 stays bare here."])
def test_a_bare_reference_outside_a_going_deeper_box_fails(tmp_path, text):
    found = _convention_edit(tmp_path, _with_cell(text))
    assert any("outside a 'Going deeper'" in v for v in found), found


@pytest.mark.parametrize("text", ["<details><summary>Going deeper: x</summary>\n\n"
                                  "ADR 0019, #123.\n</details>",
                                  f"See [ADR 0019]({MAIN}).",
                                  'The colour #0072B2 and #555555 are no issues.'])
def test_a_reference_in_a_box_a_link_or_a_colour_passes(tmp_path, text):
    assert _convention_edit(tmp_path, _with_cell(text)) == []


def test_a_link_to_another_branch_and_an_a_prefixed_assumption_fail(tmp_path):
    other = f"See [ADR 0019]({MAIN.replace('/main/', '/dev/')})."
    assert any("main" in v for v in _convention_edit(tmp_path, _with_cell(other)))
    found = _convention_edit(tmp_path, _with_cell("This is assumption A3."))
    assert any("assumption N" in v for v in found), found


def test_an_exercise_in_the_old_form_fails(tmp_path):
    def old(nb):
        i = next(i for i, c in enumerate(nb["cells"])
                 if c["cell_type"] == "markdown" and EXERCISE.search(_source(c)))
        nb["cells"][i]["source"] += " Cover the next cell and try it first."
        j = next(j for j in range(i + 1, len(nb["cells"]))
                 if nb["cells"][j]["cell_type"] == "code")
        nb["cells"][j]["source"] = "print(toy_score.check_0_1(1.0, 1.0))"
        nb["cells"][j]["outputs"] = []

    found = _convention_edit(tmp_path, old)
    assert any("old exercise form" in v for v in found), found
    assert any("no skeleton" in v for v in found), found
    assert any("not 'not attempted'" in v for v in found), found


def test_an_unconverted_chapter_is_not_held_to_the_conventions():
    for path in NOTEBOOKS:                      # none left once every chapter converts
        if int(path.name[:2]) not in CONVERTED:
            assert convention_violations(json.loads(
                path.read_text(encoding="utf-8"))["cells"])


# =============================================================================
# Chapters 09 and 10 (the bridge and a case of one's own)
# =============================================================================

def _cells(name: str) -> list:
    return json.loads((TUTORIAL / name).read_text(encoding="utf-8"))["cells"]


def _code_source(cells: list) -> str:
    return "\n".join(_source(c) for c in cells if c["cell_type"] == "code")


def test_chapter_09_reads_its_feed_from_a_table_and_calls_no_private_name_or_answer():
    code = "\n".join(ln for ln in _code_source(_cells("09_bridge.ipynb")).splitlines()
                     if not ln.lstrip().startswith(("%", "!")))
    tree = ast.parse(code)
    private = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
               and n.attr.startswith("_") and getattr(n.value, "id", "") in
               ("toy", "toy_ext", "toy_world", "toy_score")]
    assert private == []
    assert not [c for c in _calls(tree) if c in ANSWER_HOOKS]
    assert "values.csv" in code and "write_ministry" not in code


def test_chapter_09_points_to_the_coproduct_the_sweeps_and_feedprep():
    prose = " ".join(_source(c) for c in _cells("09_bridge.ipynb")
                     if c["cell_type"] == "markdown")
    for name in ("toy_coproduct", "pysuto.pipeline.Sweep", "pysuto.diag.sweep",
                 "scripts/feedprep"):
        assert name in prose


def test_chapter_10_types_the_command_turns_a_knob_and_comments_every_knob():
    cells = _cells("10_your_case.ipynb")
    code = _code_source(cells)
    assert "!python -m pysuto run --case ./my_case.py --data-dir" in code
    assert re.search(r"!python -m pysuto const .*--set \w+=", code)
    assert "toy_ext.run_case" not in code and "params_from_template" not in code
    section = code[code.index("class MyConst"):code.index("%%writefile -a my_case.py")]
    knobs = [ln for ln in section.splitlines() if re.match(r"\s+[A-Z_]+:\s", ln)]
    assert len(knobs) == 11
    assert all("#" in ln for ln in knobs), [ln for ln in knobs if "#" not in ln]


# The stages that chapters 04-06 build from the library, as the reader would (#207).
INLINE_STAGES = {"04_solver": {"Solver", "ClarabelBackend"},
                 "05_posterior": {"KalmanUncProp"},
                 "06_psut_piot": {"from_opt_run"}}
WRAPPERS = {"stage4", "stage5", "stage6", "run_stage4", "run_stage5", "run_stage6"}


def _called(name: str) -> set:
    nb = json.loads((TUTORIAL / f"{name}.ipynb").read_text(encoding="utf-8"))
    return {c for cell in nb["cells"] if cell["cell_type"] == "code"
            for tree in [_code(cell)] if tree is not None for c in _calls(tree)}


@pytest.mark.parametrize("name", sorted(INLINE_STAGES))
def test_a_stage_chapter_builds_its_stage_from_the_library_and_calls_no_wrapper(name):
    called = _called(name)
    assert INLINE_STAGES[name] <= called, (name, INLINE_STAGES[name] - called)
    assert not called & WRAPPERS, (name, called & WRAPPERS)


def test_chapter_04_names_the_guess_file_and_chapter_06_names_the_ghost_flow():
    def prose(name):
        nb = json.loads((TUTORIAL / f"{name}.ipynb").read_text(encoding="utf-8"))
        return " ".join(_source(c) for c in nb["cells"] if c["cell_type"] == "markdown")

    assert "guess.json" in prose("04_solver")
    ghost = prose("06_psut_piot")
    assert "ghost flow" in ghost.lower() and "chapter 08" in ghost.lower()
    assert "almost nothing" not in ghost.lower()
