"""Small multiples: the certified front W*(k)/W_full of every real-life log (the synthetic examples
of [1] on request) with the minimum sound DFG (k_min) and the knees k*_3 (Kneedle, main window,
mean degree at most 3) and k*_4 (wide window, up to 2(|V| - 1) edges), all three also dotted, and
the five heuristics at their own edge counts.

One panel per dataset, with k_min and the knees marked with their coverage. The title of a panel gives |V| and
the coverage W*(k)/W_full at k_min and at the knees. Heuristics whose markers would overlap are
spread horizontally around their mean edge count (:func:`spread_markers`);
budget labels that would overlap are written on alternate sides of their lines. A
heuristic above the front is a warning here and an error in the verify gate (``--strict``). The
heuristics with the Greedy step have filled markers: TWE+G and SMf+G the shapes of TWE and SMf,
G a shape of its own. The legend fills the empty panels after the last log.
``k_star``, ``k_star4`` and ``group`` are optional columns of ``datasets.csv``; without them the
knees are left out.

Caption template (EN): *Exact frontier W*(k)/W_full of each real-life log. Square: the minimal
sound DFG (k_min); circle: the knee k*_3 (mean degree at most 3); diamond: the knee k*_4 (up to
2(|V| - 1) edges); dotted: k_min and the knees; other markers: the heuristics of [1] at their own edge
counts (filled: with the Greedy step). Titles: |V| and the coverage at k_min and at the knees.*

usage: python -m dfgx.figures.pareto_grid --data DIR --out PATH [--ncols 3] [--with-examples]
"""
from __future__ import annotations

import argparse
import math

from .inputs import load_checked
from .style import (
    COL,
    FAMILIES,
    HEUR_FILLED,
    HEUR_MARKER,
    LEGEND_ORDER,
    WIDTH_FULL,
    apply_style,
    number_text,
    save,
)

BUDGETS = (("k_min", "$k_{min}$"), ("k_star", "$k^*_3$"), ("k_star4", "$k^*_4$"))
KMIN_COL, KNEE_COL, KNEE4_COL = COL["knee"], COL["pent"], COL["knee4"]
DOTS_UP_TO = 60                           # fronts with more points are drawn as a line only


def budget_labels(r, width: float, min_gap: float = 0.1) -> list[tuple[int, str, str]]:
    """(k, label, horizontal alignment) per distinct budget; equal budgets share one label."""
    marks: dict[int, list[str]] = {}
    for key, lab in BUDGETS:
        if _known(r, key):
            marks.setdefault(int(r[key]), []).append(lab)
    out, last_k, last_side = [], None, "left"
    for k in sorted(marks):
        close = last_k is not None and (k - last_k) < min_gap * width
        side = ("left" if last_side == "right" else "right") if close else "right"
        out.append((k, "=".join(marks[k]), side))
        last_k, last_side = k, side
    return out


def _known(r, key) -> bool:
    return key in r and r[key] == r[key] and r[key] is not None          # present and not NaN


def k_range(r, front, heur, report=print) -> tuple[int, int]:
    """Budgets shown: from k_min to at least the end of the sparse window,
    max(floor(1.5|V|), k_min + 5), one edge past the knees, and past the densest
    heuristic by 2 edges or 5% of its distance from k_min, whichever is larger,
    within the computed front (which also caps them at |E|)."""
    k_min = int(r["k_min"])
    want = [max(3 * int(r["n_vertices"]) // 2, k_min + 5),
            *(int(r[c]) + 1 for c in ("k_star", "k_star4") if _known(r, c))]
    if len(heur):
        k_h = int(heur["k"].max())
        want.append(k_h + max(2, round(0.05 * (k_h - k_min))))
    end = int(front["k"].max())
    if end < max(want):
        report(f"{r.get('dataset', '?')}: front ends at {end}, before {max(want)}")
    return k_min, min(end, max(want))


def coverage(front, k: int, w_full: int) -> float:
    return 100 * float(front.loc[front["k"] == k, "W"].iloc[0]) / w_full


def spread_markers(points, x_range: float, y_range: float, fixed=(), sep_x: float = 0.035, sep_y: float = 0.07):
    """x positions of the markers ``points`` = [(name, x, y)] so that none overlap.

    Markers closer than ``sep_x`` of ``x_range`` horizontally and ``sep_y`` of ``y_range``
    vertically (also through a chain of such neighbours) form a group; the markers of a group
    are placed ``sep_x`` apart around their mean x, in the order of x and of :data:`FAMILIES`,
    leaving free the places of ``fixed`` markers [(x, y)] in the group (k_min, the knee),
    which do not move. Single markers stay where they are. Returns {name: x}."""
    rank = {f: i for i, f in enumerate(FAMILIES)}
    pts = sorted(points, key=lambda p: (p[1], rank.get(p[0], len(rank))))
    allp = [(p[1], p[2]) for p in pts] + [tuple(f) for f in fixed]
    dx, dy = sep_x * x_range, sep_y * y_range
    parent = list(range(len(allp)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(len(allp)):
        for j in range(i + 1, len(allp)):
            if abs(allp[i][0] - allp[j][0]) < dx and abs(allp[i][1] - allp[j][1]) < dy:
                parent[root(j)] = root(i)
    groups: dict[int, list[int]] = {}
    for i in range(len(pts)):
        groups.setdefault(root(i), []).append(i)
    out = {}
    for g, members in groups.items():
        if len(members) == 1 and all(root(len(pts) + f) != g for f in range(len(fixed))):
            out[pts[members[0]][0]] = pts[members[0]][1]
            continue
        blocked = [allp[len(pts) + f][0] for f in range(len(fixed)) if root(len(pts) + f) == g]
        centre = sum(pts[i][1] for i in members) / len(members)
        first = 0 if len(members) % 2 else 0.5           # an even group straddles its centre
        slots, j = [], 0
        while len(slots) < len(members):
            for s in ((first + j,) if j == 0 and first == 0 else (first + j, -(first + j))):
                x = centre + s * dx
                if all(abs(x - b) >= 0.9 * dx for b in blocked) and len(slots) < len(members):
                    slots.append(x)
            j += 1
        for i, x in zip(members, sorted(slots)):
            out[pts[i][0]] = x
    return out


def panel(ax, r, front, heur, report=print):
    from matplotlib.ticker import MaxNLocator

    k_lo, k_hi = k_range(r, front, heur, report=report)
    f = front[(front["k"] >= k_lo) & (front["k"] <= k_hi)]
    y = 100 * f["W"] / r["W_full"]
    span = k_hi - k_lo + 2
    x_lo, x_hi = k_lo - 0.06 * span - 0.6, k_hi + 0.03 * span + 0.6
    ax.plot(f["k"], y, color=COL["fit"], lw=1.3, zorder=2, solid_capstyle="round")
    if len(f) <= DOTS_UP_TO:
        ax.plot(f["k"], y, "o", ms=1.9, color=COL["fit"], zorder=2)
    heur_y = list(100 * heur["W"] / r["W_full"]) if len(heur) else []
    ylo, yhi = min([*y, *heur_y]), max(y)
    pad = 0.06 * (yhi - ylo) if yhi > ylo else 1.0
    points = [(h["model"], int(h["k"]), 100 * h["W"] / r["W_full"]) for _, h in heur.iterrows()]
    fixed = [(int(r["k_min"]), coverage(front, int(r["k_min"]), r["W_full"]))]
    for c in ("k_star", "k_star4"):
        if _known(r, c):
            fixed.append((int(r[c]), coverage(front, int(r[c]), r["W_full"])))
    xs = spread_markers(points, x_hi - x_lo, yhi + 3.5 * pad - (ylo - pad), fixed)
    for name, _, yh in points:
        filled = name in HEUR_FILLED
        ax.plot(xs[name], yh, HEUR_MARKER[name], ms=3.6, mew=0.8, zorder=3,
                mfc=COL["ink2"] if filled else "white", mec=COL["ink"])
    k_min = int(r["k_min"])
    cov_min = coverage(front, k_min, r["W_full"])
    ax.plot(k_min, cov_min, "s", ms=4.6, color=KMIN_COL, mec="white", mew=0.7, zorder=4)
    sub = f"$k_{{min}}$ = {k_min} ({number_text(cov_min)}%)"
    for c, lab, marker, ms, col, z in (("k_star", "$k^*_3$", "o", 5.6, KNEE_COL, 5),
                                       ("k_star4", "$k^*_4$", "D", 4.2, KNEE4_COL, 6)):
        if _known(r, c):
            k = int(r[c])
            cov = coverage(front, k, r["W_full"])
            ax.plot(k, cov, marker, ms=ms, color=col, mec="white", mew=0.8, zorder=z)
            sub += f"  {lab} = {k} ({number_text(cov)}%)"
    ax.set_ylim(ylo - pad, yhi + 3.5 * pad)
    ax.set_xlim(x_lo, x_hi)
    for k, lab, side in budget_labels(r, span):
        ax.axvline(k, color=COL["muted"], lw=0.6, ls=(0, (1, 1.5)), zorder=1)
        ax.text(k, yhi + 3.3 * pad, lab, rotation=90, ha=side, va="top", fontsize=5.5, color=COL["ink2"])
    ax.set_title(f"{r['label']}  (|V| = {int(r['n_vertices'])})", fontsize=7, pad=11)
    ax.text(0.5, 1.02, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=6, color=COL["ink2"])
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(4))


def legend_handles():
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=COL["fit"], lw=1.3, marker="o", ms=1.9, label="exact frontier $W^*(k)$"),
         Line2D([], [], ls="", marker="s", ms=4.6, color=KMIN_COL, mec="white", label="minimum sound DFG ($k_{min}$)"),
         Line2D([], [], ls="", marker="o", ms=5.6, color=KNEE_COL, mec="white", label="sparse knee $k^*_3$ (mean degree $\\leq 3$)"),
         Line2D([], [], ls="", marker="D", ms=4.2, color=KNEE4_COL, mec="white",
                label="wide knee $k^*_4$ (up to $2(|V|-1)$ edges)"),
         Line2D([], [], color=COL["muted"], lw=0.6, ls=(0, (1, 1.5)), label="$k_{min}$, $k^*_3$, $k^*_4$")]
    heur = [Line2D([], [], ls="", marker=HEUR_MARKER[f], ms=4, mew=0.8, mec=COL["ink"],
                   mfc=COL["ink2"] if f in HEUR_FILLED else "white", label=f) for f in LEGEND_ORDER]
    return h, heur


def shown(inp, with_examples: bool = False):
    """The datasets with a front, real-life logs only unless ``with_examples``."""
    ds = inp.datasets[inp.datasets["dataset"].isin(inp.fronts)]
    if not with_examples:
        ds = ds[ds["group"] == "real"]
    return ds.reset_index(drop=True)


def make(data_dir, out, ncols=3, strict=False, report=print, with_examples=False):
    import matplotlib.pyplot as plt

    inp = load_checked(data_dir, strict, report)
    apply_style()
    ds = shown(inp, with_examples)
    missing = sorted(set(inp.datasets["dataset"]) - set(inp.fronts))
    if missing:
        report("no front file for: " + ", ".join(missing))
    nrows = math.ceil(len(ds) / ncols)
    spare = nrows * ncols - len(ds)
    top = 0.0 if spare else 0.36                     # legend in the empty panels, else above the grid
    height = 0.3 + top + 1.62 * nrows
    fig, axes = plt.subplots(nrows, ncols, figsize=(WIDTH_FULL, height), squeeze=False)
    axes = axes.ravel()
    for ax, (_, r) in zip(axes, ds.iterrows()):
        heur = inp.models[(inp.models["dataset"] == r["dataset"]) & inp.models["model"].isin(FAMILIES)]
        panel(ax, r, inp.fronts[r["dataset"]], heur, report=report)
    for ax in axes[len(ds):]:
        ax.axis("off")
    fig.supxlabel("edge budget $k$", fontsize=8, y=0.004)
    fig.supylabel("retained weight $W/W_{full}$ [%]", fontsize=8, x=0.004)
    fig.tight_layout(rect=(0, 0, 1, 1 - top / height), h_pad=0.9, w_pad=0.8)
    h, heur = legend_handles()
    style = {"frameon": False, "fontsize": 6.5, "handlelength": 1.6, "columnspacing": 1.2}
    if spare:
        boxes = [ax.get_position() for ax in axes[len(ds):]]
        x0, y0 = min(b.x0 for b in boxes), min(b.y0 for b in boxes)
        x1, y1 = max(b.x1 for b in boxes), max(b.y1 for b in boxes)
        fig.legend(handles=h + heur, loc="center", ncol=2 if spare > 1 else 1,
                   bbox_to_anchor=(x0, y0, x1 - x0, y1 - y0), bbox_transform=fig.transFigure, **style)
    else:
        fig.legend(handles=[x for pair in zip(h, heur) for x in pair], loc="upper center", ncol=5,
                   bbox_to_anchor=(0.5, 1.0), **style)
    return save(fig, out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ncols", type=int, default=3)
    ap.add_argument("--strict", action="store_true", help="stop on warnings too (verify gate)")
    ap.add_argument("--with-examples", action="store_true", help="also the synthetic examples of [1]")
    a = ap.parse_args(argv)
    make(a.data, a.out, a.ncols, a.strict, with_examples=a.with_examples)


if __name__ == "__main__":
    main()
