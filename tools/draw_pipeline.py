"""draw_pipeline.py
==================
Redraws ``src/pysuto/tutorial/pipeline.svg``, the figure of chapter 00: the six stages of
the pipeline as six boxes in a row (feeds → prior → rows → QP → posterior → PSUT). The
file is plain SVG text written by this script, so it needs no plotting library and loads
nothing from outside. Every chapter's breadcrumb names one of the six boxes.

Run it from anywhere; it takes no argument and writes the file in place:

    python tools/draw_pipeline.py
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "src" / "pysuto" / "tutorial" / "pipeline.svg"

# (name, stage line, what the stage does in two lines, colour) of the six boxes, left to
# right, in the Okabe-Ito palette. The notebook's breadcrumb reads the names from here.
STAGES = [
    ("feeds", "Stage 1 · chapter 01", ("each source as", "values with a σ"), "#0072B2"),
    ("prior", "Stage 2 · chapter 02", ("pool the feeds,", "fill the gaps"), "#56B4E9"),
    ("rows", "Stage 3 · chapter 03", ("balances as hard", "and soft rows"), "#009E73"),
    ("QP", "Stage 4 · chapter 04", ("one σ-weighted QP", "for each year"), "#E69F00"),
    ("posterior", "Stage 5 · chapter 05", ("a σ and an interval", "per flow"), "#D55E00"),
    ("PSUT", "Stage 6 · chapter 06", ("one supply-use table,", "any view"), "#CC79A7"),
]
BOX_W, BOX_H, GAP, MARGIN, TOP = 150, 120, 26, 24, 64
WIDTH  = 2 * MARGIN + len(STAGES) * BOX_W + (len(STAGES) - 1) * GAP
HEIGHT = TOP + BOX_H + 24
FONT   = 'font-family="Helvetica, Arial, sans-serif"'


def _box(i: int, name: str, stage: str, lines: tuple, colour: str) -> str:
    x = MARGIN + i * (BOX_W + GAP)
    cx = x + BOX_W / 2
    return (
        f'  <rect x="{x}" y="{TOP}" width="{BOX_W}" height="{BOX_H}" rx="10" '
        f'fill="#ffffff" stroke="{colour}" stroke-width="3"/>\n'
        f'  <rect x="{x}" y="{TOP}" width="{BOX_W}" height="30" rx="10" '
        f'fill="{colour}"/>\n'
        f'  <rect x="{x}" y="{TOP + 18}" width="{BOX_W}" height="12" fill="{colour}"/>\n'
        f'  <text x="{cx}" y="{TOP + 21}" text-anchor="middle" {FONT} font-size="13" '
        f'fill="#ffffff">{stage}</text>\n'
        f'  <text x="{cx}" y="{TOP + 66}" text-anchor="middle" {FONT} font-size="24" '
        f'font-weight="bold" fill="#1a1a1a">{name}</text>\n'
        + "".join(
            f'  <text x="{cx}" y="{TOP + 88 + 15 * k}" text-anchor="middle" {FONT} '
            f'font-size="12" fill="#333333">{line}</text>\n'
            for k, line in enumerate(lines)))


def _arrow(i: int) -> str:
    x0 = MARGIN + (i + 1) * BOX_W + i * GAP + 3
    y = TOP + BOX_H / 2
    return (f'  <path d="M {x0} {y} L {x0 + GAP - 8} {y}" stroke="#1a1a1a" '
            f'stroke-width="2.5" fill="none" marker-end="url(#head)"/>\n')


def draw() -> str:
    """The figure as SVG text."""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" aria-labelledby="t d">\n',
        '  <title id="t">The six stages of the pySUTO pipeline</title>\n',
        '  <desc id="d">Feeds, prior, rows, QP, posterior and PSUT: sources that '
        'disagree go in on the left, one consistent supply-use table with its '
        'uncertainty comes out on the right.</desc>\n',
        '  <defs><marker id="head" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="#1a1a1a"/></marker></defs>\n',
        f'  <rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>\n',
        f'  <text x="{MARGIN}" y="34" {FONT} font-size="15" fill="#1a1a1a">'
        f'Sources that disagree go in</text>\n',
        f'  <text x="{WIDTH - MARGIN}" y="34" text-anchor="end" {FONT} font-size="15" '
        f'fill="#1a1a1a">One consistent table, with its uncertainty, comes out</text>\n',
    ]
    for i, (name, stage, lines, colour) in enumerate(STAGES):
        parts.append(_box(i, name, stage, lines, colour))
        if i < len(STAGES) - 1:
            parts.append(_arrow(i))
    parts.append("</svg>\n")
    return "".join(parts)


def main() -> int:
    DEST.write_text(draw(), encoding="utf-8")
    print(f"wrote {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
