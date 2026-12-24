"""Shared style of the figures of the article.

Lettering: "DFGX Roman" (``fonts/``), TrueType copies of Latin Modern Roman 10, the typeface
of the article's text, with the Computer Modern fonts of matplotlib for mathematics, so that
the figures match the text.
"""
from __future__ import annotations

import re
from pathlib import Path

# first slots of a CVD-checked categorical palette
COL = {
    "fit": "#2a78d6",      # Δ fitness / OPT(k_H)
    "pent": "#eb6834",     # Δ P_ent / heuristic H
    "knee": "#1baf7a",     # OPT(k*_3), the knee DFG of the main window; OPT(k_min) in the fronts
    "knee4": "#8a5cd1",    # OPT(k*_4), the knee DFG of the wide window
    "ink": "#0b0b0b",
    "ink2": "#52514e",
    "muted": "#8a8984",
    "grid": "#e6e5e0",
}
FAMILIES = ["G", "TWE+G", "SMf+G", "TWE", "SMf"]
# TWE+G and SMf+G share the shape of TWE and SMf, filled (the Greedy step); G has its own shape
HEUR_MARKER = {"G": "X", "TWE+G": "D", "SMf+G": "^", "TWE": "D", "SMf": "^"}
HEUR_FILLED = ("G", "TWE+G", "SMf+G")
LEGEND_ORDER = ["G", "TWE", "TWE+G", "SMf", "SMf+G"]

FONT_DIR = Path(__file__).resolve().parent / "fonts"
FONT_FAMILY = "DFGX Roman"

MINUS = "\u2212"


def number_text(v: float, places: int = 0, sign: bool = False) -> str:
    """``v`` rounded as the numbers of the text (halves away from zero on the exact value,
    :func:`dfgx.report.fmt.rounded`), with a typographic minus and, with ``sign``, a plus."""
    from ..report.fmt import rounded

    d = rounded(v, places)
    body = format(abs(d), "f")
    if d == 0:
        return body
    return (MINUS if d < 0 else "+" if sign else "") + body


MM = 1 / 25.4                 # Elsevier: 90 mm single column, 190 mm double column
WIDTH_FULL = 190 * MM
WIDTH_SINGLE = 90 * MM


def apply_style() -> None:
    import logging

    import matplotlib as mpl

    # fontTools warns about harmless quirks of system fonts (e.g. macOS Helvetica) when
    # matplotlib embeds them in a PDF ("extra bytes in post.stringData", "'created' timestamp")
    logging.getLogger("fontTools").setLevel(logging.ERROR)

    from matplotlib import font_manager

    mpl.use("Agg")
    known = {f.fname for f in font_manager.fontManager.ttflist}
    for path in sorted(FONT_DIR.glob("*.ttf")):
        if str(path) not in known:
            font_manager.fontManager.addfont(str(path))
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [FONT_FAMILY, "DejaVu Serif"],     # DejaVu only for glyphs Latin Modern lacks
        "mathtext.fontset": "cm",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": COL["ink2"], "axes.linewidth": 0.6, "axes.labelcolor": COL["ink"],
        "xtick.color": COL["ink2"], "ytick.color": COL["ink2"], "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,          # TrueType; journals reject Type 3 fonts
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "svg.hashsalt": "dfgx", "pdf.compression": 6,
    })


def short_label(label: str) -> str:
    """The name of a log without its description in brackets: "BPIC 2011 (Hospital Log)" ->
    "BPIC 2011" (the full names are in the tables and the captions)."""
    return re.sub(r"\s*\([^()]*\)$", "", str(label))


def row_label(r) -> str:
    return f"{short_label(r['label'])} ({int(r['n_vertices'])})"


def save(fig, out: str | Path, tight: bool = True) -> tuple[Path, Path]:
    """PDF (no creation date, so the same data give the same file) and PNG; ``tight=False``
    keeps the whole figure, so that the parts of one figure keep their width and line up."""
    import matplotlib.pyplot as plt

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = out.with_suffix(".pdf"), out.with_suffix(".png")
    kw = {} if tight else {"bbox_inches": fig.bbox_inches}
    fig.savefig(pdf, metadata={"CreationDate": None, "Producer": None}, **kw)
    fig.savefig(png, metadata={"Software": None}, **kw)
    plt.close(fig)
    return pdf, png
