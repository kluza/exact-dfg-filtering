#!/usr/bin/env python3
"""The panels of the figure of the illustrative example of the article from
tests/data/illustrative_example/illustrative_example.json: one PDF (and a PNG preview) per panel,
combined into subfigures by LaTeX.

    uv run python tools/illustrative_example/draw_figure.py              # -> results/illustrative/
    uv run python tools/illustrative_example/draw_figure.py --out FOLDER
    uv run python tools/illustrative_example/draw_figure.py --no-tex     # without LaTeX (mathtext)

Panels (no titles; the captions are in LaTeX):
    a  full DFG with weights               b  frontier W*(k), gains, chords of both knee windows,
                                              knees, heuristics
    c  OPT(k_min)                          d  OPT(k*_3), the knee DFG of the main window
    e  G (= TWE+G = SMf+G)                 f  OPT at the budget of G
    g  TWE                                 h  OPT at the budget of TWE (here also OPT(k*_4))
    i  SMf                                 j  OPT at the budget of SMf
Every panel is 3.07 in wide, for a subfigure of 0.49\\textwidth in the review,12pt layout with
1 in margins on A4 (\\textwidth = 453 pt); all graphs share one scale and height. Panel b uses
the markers of the frontier figure of the pipeline (dfgx.figures.pareto_grid): heuristics in
black and grey (filled: with the Greedy step), k_min a green square, the knee k*_3 an orange
circle with the chord of its window [k_min, k_max^(3)] (dashed), the knee k*_4 a purple diamond
with the chord of the wide window [k_min, k_max^(4)] (dotted, here the whole front); markers that
would overlap are spread horizontally. By default the text is set by LaTeX (Computer Modern, as
in the article; needs the amssymb and cm-super packages), with the fonts embedded in the PDF.
"""
from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch  # noqa: E402

from dfgx.figures.pareto_grid import spread_markers  # noqa: E402
from dfgx.figures.style import COL, FAMILIES, HEUR_FILLED, HEUR_MARKER  # noqa: E402

SRC, SNK = "|>", "[]"
WIDTH = 3.07                    # inches, one subfigure of 0.49\textwidth (review,12pt, A4, 1 in margins)
FRONT_HEIGHT = 1.85             # inches, panel (b)
# panel (b): the colours and markers of the frontier figure of the pipeline
FRONT_COL, KMIN_COL, KNEE_COL, INK, INK2 = COL["fit"], COL["knee"], COL["pent"], COL["ink"], COL["ink2"]
KNEE4_COL = COL["knee4"]
FS_NODE, FS_WEIGHT, FS_TEXT, FS_TICK = 7.5, 6.0, 7.0, 6.5
# Weight labels: each label sits on its own arc, at the point (fraction t of the arc from the tail)
# that keeps it clear of the other arcs, labels and vertices of the full DFG; the same points are
# used in every panel, so that a label does not move between the panels.
T_CANDIDATES = [0.5, 0.44, 0.56, 0.38, 0.62, 0.32, 0.68, 0.26, 0.74, 0.2, 0.8, 0.15, 0.85]
T_FIXED = {("D", "B"): 0.44}      # set by eye: halfway between the arcs of (A, C) and (A, F)
PANELS = [("a_full_dfg", "full"), ("b_frontier", "front"),
          ("c_opt_kmin", "OPT:k_min"), ("d_opt_knee", "OPT:knee"),
          ("e_greedy", "G"), ("f_opt_greedy_budget", "OPT:budget:G"),
          ("g_twe", "TWE"), ("h_opt_twe_budget", "OPT:budget:TWE"),
          ("i_smf", "SMf"), ("j_opt_smf_budget", "OPT:budget:SMf")]


def setup(tex: bool):
    common = {"font.size": FS_TEXT, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
              "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "savefig.dpi": 300}
    if tex:
        plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                             "text.latex.preamble": r"\usepackage{amsmath,amssymb}", **common})
    else:
        plt.rcParams.update({"text.usetex": False, "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
                             "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, **common})


def node_label(v):
    return {SRC: r"$\triangleright$", SNK: r"$\blacksquare$"}.get(v, v)


class Example:
    def __init__(self, path: Path):
        ex = json.load(open(path, encoding="utf-8"))
        L = ex
        self.ex = ex
        self.pos = {v: tuple(p) for v, p in L["layout"].items()}
        self.curve = {(c["from"], c["to"]): c["rad"] for c in L["curve"]}
        self.rules = ex["drawing_rules"]
        col = self.rules["colours"]
        self.GRAY, self.DARK, self.ORANGE, self.BLUE = col["unused"], col["full"], col["heuristics"], col["optima"]
        self.R = self.rules["node_radius"]
        self.w = {(e["from"], e["to"]): e["weight"] for e in ex["dfg_edges"]}
        self.H, self.O, self.b = ex["heuristics"], ex["optima"], ex["budgets"]
        self.W = {int(k): v for k, v in ex["frontier_full"].items()}
        xs = [x for x, _ in self.pos.values()]
        ys = [y for _, y in self.pos.values()]
        self.xlim = (min(xs) - 0.32, max(xs) + 0.32)
        self.ylim = (min(ys) - 0.26, max(ys) + 0.30)

    def rad(self, a, c):
        """Curvature of edge (a, c): fixed in the layout, else the rules of drawing_rules."""
        if (a, c) in self.curve:
            return self.curve[(a, c)]
        (x1, y1), (x2, y2) = self.pos[a], self.pos[c]
        dx, dy = x2 - x1, y2 - y1
        n = math.hypot(dx, dy)
        if (c, a) in self.w:
            return self.rules["reciprocal_pairs_rad"]
        for v, (x, y) in self.pos.items():
            if v in (a, c):
                continue
            t = max(0, min(1, ((x - x1) * dx + (y - y1) * dy) / (n * n)))
            if math.hypot(x1 + t * dx - x, y1 + t * dy - y) < self.rules["passing_threshold"]:
                r = self.rules["edge_passing_a_node_rad"]
                if y1 == y2:            # along a row: above the main row, below the lower rows
                    up = y1 >= self.pos[SRC][1]
                    r = -r if (dx > 0) == up else r
                return r
        return 0.0

    def arc(self, a, c):
        """End points (shortened by the vertex radius) and control point of the arc3 curve of (a, c)."""
        (x1, y1), (x2, y2) = self.pos[a], self.pos[c]
        dx, dy = x2 - x1, y2 - y1
        n = math.hypot(dx, dy)
        rad = self.rad(a, c)
        p = (x1 + dx / n * self.R, y1 + dy / n * self.R)
        q = (x2 - dx / n * self.R, y2 - dy / n * self.R)
        ctrl = ((p[0] + q[0]) / 2 + rad * (q[1] - p[1]), (p[1] + q[1]) / 2 - rad * (q[0] - p[0]))
        return p, q, ctrl, rad

    @staticmethod
    def bezier(p, q, ctrl, t):
        return tuple((1 - t) ** 2 * p[i] + 2 * t * (1 - t) * ctrl[i] + t ** 2 * q[i] for i in (0, 1))

    def label_points(self):
        """Position of every weight label, chosen on the full DFG (see T_CANDIDATES)."""
        if getattr(self, "_labels", None):
            return self._labels
        xr = self.xlim[1] - self.xlim[0]
        unit = WIDTH * 72 / xr                                   # points per data unit
        hh = (0.72 * FS_WEIGHT + 2) / 2 / unit                   # half height of a label, with margin
        gap = 0.75 / unit                                        # labels may come this close to each other
        poly = {e: [self.bezier(*self.arc(*e)[:3], i / 80) for i in range(81)] for e in self.w}
        placed = {}
        # the most constrained labels first: those with many arcs of other edges nearby
        def crowd(e):
            m = self.bezier(*self.arc(*e)[:3], 0.5)
            return -sum(math.hypot(x - m[0], y - m[1]) < 0.6 for f in self.w if f != e for x, y in poly[f])
        for e in sorted(self.w, key=lambda f: (f not in T_FIXED, crowd(f))):
            hw = (0.52 * FS_WEIGHT * len(str(self.w[e])) + 2) / 2 / unit
            best = None
            for t in [T_FIXED[e]] if e in T_FIXED else T_CANDIDATES:
                x, y = self.bezier(*self.arc(*e)[:3], t)
                cost = abs(t - 0.5)
                cost += 10 * sum(abs(px - x) < hw and abs(py - y) < hh for f in self.w if f != e for px, py in poly[f])
                # and preferably not right next to another arc
                cost += 0.5 * sum(abs(px - x) < hw + 0.1 and abs(py - y) < hh + 0.08
                                  for f in self.w if f != e for px, py in poly[f])
                cost += 100 * sum(abs(lx - x) < hw + lw - gap and abs(ly - y) < 2 * (hh - gap)
                                  for lx, ly, lw in placed.values())
                # clear of the vertices and of the arrowheads that end at them
                cost += 100 * sum(math.hypot(max(abs(vx - x) - hw, 0), max(abs(vy - y) - hh, 0)) < self.R + 0.12
                                  for vx, vy in self.pos.values())
                if best is None or cost < best[0]:
                    best = (cost, x, y)
            placed[e] = (best[1], best[2], hw)
        self._labels = {e: (x, y) for e, (x, y, _) in placed.items()}
        return self._labels

    def graph(self, kept, color, show_all=False):
        xr, yr = self.xlim[1] - self.xlim[0], self.ylim[1] - self.ylim[0]
        fig = plt.figure(figsize=(WIDTH, WIDTH * yr / xr))
        ax = fig.add_axes((0, 0, 1, 1))
        labels = self.label_points()
        for a, c in sorted(self.w, key=lambda e: (show_all or e in kept)):     # grey edges first
            p, q, _, rad = self.arc(a, c)
            sel = show_all or (a, c) in kept
            col = color if sel else self.GRAY
            ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                         mutation_scale=6.5 if sel else 5, lw=(0.8 if show_all else 1.15) if sel else 0.5,
                                         color=col, zorder=2 if sel else 1, shrinkA=0, shrinkB=0.5))
            if sel:
                lx, ly = labels[(a, c)]
                ax.text(lx, ly, str(self.w[(a, c)]), color=col, fontsize=FS_WEIGHT, ha="center", va="center",
                        zorder=4, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
        for v, (x, y) in self.pos.items():
            ax.add_patch(Circle((x, y), self.R, fc="white", ec="black", lw=0.6, zorder=3))
            ax.text(x, y, node_label(v), ha="center", va="center", fontsize={SRC: 9, SNK: 6}.get(v, FS_NODE), zorder=5)
        ax.set_xlim(*self.xlim)
        ax.set_ylim(*self.ylim)
        ax.set_aspect("equal")
        ax.axis("off")
        return fig

    def front(self):
        b, W, H = self.b, self.W, self.H
        kmin, kmax, knee, knee4, kmax4 = b["k_min"], b["k_max"], b["knee"], b["knee4"], b["k_max4"]
        E = self.ex["E"]
        ks = list(range(kmin, E + 1))
        MUTED, GRID = "#6b6b68", "#e9e9e6"
        fig = plt.figure(figsize=(WIDTH, FRONT_HEIGHT))
        ax = fig.add_axes((0.135, 0.17, 0.855, 0.82))
        lo, hi = 122, 238
        x_lo, x_hi = kmin - 0.5, E + 0.5
        # the two knee windows: the chord of Kneedle and the largest distance above it (k*_3 dashed, k*_4 dotted)
        ax.text(kmax + 0.12, W[kmax] - 4, r"$k^{(3)}_{\max}$", color=self.DARK, fontsize=FS_TICK, ha="left", va="top")
        ax.text(kmax4 - 0.05, W[kmax4] - 12, r"$k^{(4)}_{\max}$", color=self.DARK, fontsize=FS_TICK, ha="right", va="top")
        for lo_k, hi_k, k_star, ls, col in ((kmin, kmax, knee, (0, (3.5, 2.5)), self.DARK),
                                            (kmin, kmax4, knee4, (0, (1, 1.6)), KNEE4_COL)):
            chord = lambda k, lo_k=lo_k, hi_k=hi_k: W[lo_k] + Fraction(W[hi_k] - W[lo_k], hi_k - lo_k) * (k - lo_k)  # noqa: E731
            ax.plot([lo_k, hi_k], [W[lo_k], W[hi_k]], color=MUTED if col == self.DARK else col, lw=0.8, ls=ls, zorder=2)
            ax.vlines(k_star, float(chord(k_star)), W[k_star], color=col, lw=1.1, zorder=2)
        # heuristics, with the gap to the frontier at the same number of edges (dotted)
        points = [(h, H[h]["k"], H[h]["W"]) for h in FAMILIES]
        xs = spread_markers(points, x_hi - x_lo, hi - lo, fixed=[(kmin, W[kmin]), (knee, W[knee]), (knee4, W[knee4])])
        for k in sorted({p[1] for p in points}):
            ax.vlines(k, min(p[2] for p in points if p[1] == k), W[k], color=MUTED, lw=0.7, ls=(0, (1, 1.3)), zorder=2)
        for name, k, wh in points:
            ax.plot(xs[name], wh, HEUR_MARKER[name], ms=3.6, mew=0.8, zorder=4,
                    mfc=INK2 if name in HEUR_FILLED else "white", mec=INK)
        # the frontier with the marginal gain of every edge
        ax.plot(ks, [W[k] for k in ks], color=FRONT_COL, lw=1.3, zorder=3, solid_capstyle="round")
        ax.plot(ks, [W[k] for k in ks], "o", ms=2.4, color=FRONT_COL, zorder=3)
        for k in ks[1:]:
            ax.annotate(f"$+{W[k] - W[k - 1]}$", ((k - 0.5), (W[k - 1] + W[k]) / 2), xytext=(-1.2, 1.2),
                        textcoords="offset points", ha="right", va="bottom", fontsize=FS_WEIGHT, color=FRONT_COL)
        ax.plot([kmin], [W[kmin]], "s", ms=4.6, color=KMIN_COL, mec="white", mew=0.7, zorder=5)
        ax.text(kmin + 0.18, W[kmin] - 3, r"$k_{\min}$", fontsize=FS_TICK, color=self.DARK, ha="left", va="top")
        ax.plot([knee], [W[knee]], "o", ms=5.6, color=KNEE_COL, mec="white", mew=0.8, zorder=6)
        ax.annotate(rf"knee $k^{{*}}_{{3}}={knee}$", (knee, W[knee]), xytext=(kmin - 0.35, 224),
                    fontsize=FS_TEXT, color=self.DARK, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=3.5, relpos=(0.42, 0)))
        ax.plot([knee4], [W[knee4]], "D", ms=4.2, color=KNEE4_COL, mec="white", mew=0.8, zorder=6)
        ax.annotate(rf"knee $k^{{*}}_{{4}}={knee4}$", (knee4, W[knee4]), xytext=(knee4 - 0.75, 233),
                    fontsize=FS_TEXT, color=self.DARK, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=3.5, relpos=(0.1, 0)))
        handles = [Line2D([], [], color=FRONT_COL, lw=1.3, marker="o", ms=2.4, label=r"exact frontier $W^{*}(k)$"),
                   Line2D([], [], color=MUTED, lw=0.8, ls=(0, (3.5, 2.5)), label="chord, sparse window"),
                   Line2D([], [], color=KNEE4_COL, lw=0.8, ls=(0, (1, 1.6)), label="chord, wide window")]
        # columns G | TWE over TWE+G | SMf over SMf+G (open: plain, filled: with the Greedy step)
        mark = lambda f: Line2D([], [], ls="none", marker=HEUR_MARKER[f], ms=4, mew=0.8, mec=INK,  # noqa: E731
                                mfc=INK2 if f in HEUR_FILLED else "white", label=f.replace("+", r"$+$"))
        heur = [mark("G"), Line2D([], [], ls="none", label=" "), mark("TWE"), mark("TWE+G"), mark("SMf"), mark("SMf+G")]
        leg = ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=FS_TICK, handlelength=1.6,
                        handletextpad=0.5, labelspacing=0.3, borderaxespad=0.2, bbox_to_anchor=(1.0, 0.27))
        ax.add_artist(leg)
        hl = ax.legend(handles=heur, loc="lower right", ncol=3, frameon=True, fancybox=False, fontsize=FS_TICK,
                       handlelength=1.0, handletextpad=0.35, labelspacing=0.3, columnspacing=0.9, borderaxespad=0.35,
                       borderpad=0.35, title="heuristics", title_fontsize=FS_TICK)
        hl.get_frame().set(edgecolor="#cfcfca", linewidth=0.5, facecolor="white", alpha=1)
        hl._legend_box.align = "left"
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(lo, hi)
        ax.set_xticks(ks)
        ax.set_yticks(range(140, hi, 20))
        ax.tick_params(labelsize=FS_TICK, pad=1.5, colors=self.DARK)
        ax.set_xlabel(r"edge budget $k$", fontsize=FS_TEXT, labelpad=1)
        ax.set_ylabel(r"weight $W$", fontsize=FS_TEXT, labelpad=2)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        return fig

    def panel(self, spec):
        if spec == "full":
            return self.graph(set(self.w), self.DARK, show_all=True)
        if spec == "front":
            return self.front()
        if spec.startswith("OPT:"):
            what = spec.split(":", 1)[1]
            k = {"k_min": self.b["k_min"], "knee": self.b["knee"]}.get(what)
            if k is None:
                k = self.H[what.split(":")[1]]["k"]
            assert self.ex["n_optima"].get(str(k), 1) == 1, f"several optima at k = {k}"
            return self.graph(set(map(tuple, self.O[f"{k}#0"]["edges"])), self.BLUE)
        return self.graph(set(map(tuple, self.H[spec]["edges"])), self.ORANGE)


def main():
    data = Path(__file__).resolve().parents[2] / "tests" / "data" / "illustrative_example"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json", nargs="?", default=str(data / "illustrative_example.json"))
    ap.add_argument("--out", default="results/illustrative")
    ap.add_argument("--no-tex", action="store_true", help="without LaTeX (mathtext; fonts only similar)")
    ap.add_argument("--png-dpi", type=int, default=300)
    args = ap.parse_args()
    setup(not args.no_tex)
    ex = Example(Path(args.json))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in PANELS:
        fig = ex.panel(spec)
        fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(out / f"{name}.png", dpi=args.png_dpi)
        w, h = fig.get_size_inches()
        plt.close(fig)
        print(f"{name}: {w:.2f} x {h:.2f} in")
    print("written to", out)


if __name__ == "__main__":
    main()
