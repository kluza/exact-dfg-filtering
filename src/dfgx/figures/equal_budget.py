"""Equal-budget figure: Δ fitness and Δ P_ent (exact model minus heuristic) per log and family.

Rows: logs by
|V|; panels: heuristic families; x: difference in percentage points at the heuristic's edge
budget. Marker: the canonical optimum; bar: range over the optima found (at most ten per budget);
no marker: not computed; values outside the axis are drawn at its edge with their value
(with "P_ent = 0" when the canonical optimum has an empty intersection). With ``split`` (the
default) two blocks: (a) the logs with P_ent, (b) the others, fitness only, on an axis that
holds all of their values.

``<out>_stats.csv``: per family and metric the number of logs, wins / losses / ties of the
canonical optimum, outcomes that depend on the optimum, median and mean difference, and the
exact Wilcoxon signed-rank test (:mod:`dfgx.stats`) with Holm's correction over the families
of a metric. A metric is only tested when the smallest attainable Holm-adjusted p could fall
below α (:func:`dfgx.stats.quality.holm_testable`: with m families 2m / 2ⁿ < α, i.e. n ≥ 8 for
m = 5); otherwise the row is descriptive (``tested`` = False), as for Entropia precision on 7
logs. This file is a check computed from the figure inputs, on floats; the numbers of the
article come from :func:`dfgx.stats.quality.equal_budget_stats` on exact values (stage s11).

Caption template (EN; numbers from the stats file): *Difference between the exact model and
each heuristic at the heuristic's edge budget, in percentage points: (a) the logs with P_ent,
(b) the logs for which P_ent is not computed. Rows: logs, ordered by |V| (in brackets).
Circles: trace fitness (DFG alignments); diamonds: P_ent (Entropia, 3 skips). Markers show the
canonical optimum; bars show the range over the optima found (at most ten per budget). Values outside the axis: a
triangle at its edge, with the value. Panel headers: medians over the logs of the block.*

usage: python -m dfgx.figures.equal_budget --data DIR --out PATH [--families ...] [--xlim -15,45]
"""
from __future__ import annotations

import argparse
import math
from fractions import Fraction

from .inputs import load_checked, quality
from .style import COL, FAMILIES, WIDTH_FULL, apply_style, number_text, row_label, save

METRICS = [  # key, heuristic column in models.csv, label, colour, marker, y offset
    ("fit", "fitness", "Δ fitness (DFG alignments)", COL["fit"], "o", +0.17),
    ("pent", "p_ent", "Δ $P_{ent}$ (Entropia)", COL["pent"], "D", -0.17),
]
EPS = 1e-9


def deltas(inp, families, report=print):
    """One row per (dataset, family) of the heuristics; the exact values joined from equal_budget.csv."""
    heur = inp.models[inp.models["model"].isin(families)].rename(columns={"model": "family"})
    df = heur[["dataset", "family", "k", "fitness", "p_ent"]].merge(
        inp.equal_budget, on=["dataset", "family"], how="left", suffixes=("_heur", ""))
    missing = df[df["n_opt"].isna()][["dataset", "family"]]
    if len(missing):
        report("no equal-budget row (left out): " + ", ".join(f"{d}/{f}" for d, f in missing.itertuples(index=False)))
    df = df[df["n_opt"].notna()].copy()
    for key, hcol, *_ in METRICS:
        for s in ("", "_lo", "_hi"):
            df[f"d_{key}{s}"] = 100 * (df[f"{key}_opt{s}"] - df[hcol])
    return df


def outcome(row, key) -> str:
    lo, hi = row[f"d_{key}_lo"], row[f"d_{key}_hi"]
    if math.isnan(lo):
        return "n/a"
    if lo > EPS:
        return "win"
    if hi < -EPS:
        return "loss"
    if abs(lo) <= EPS and abs(hi) <= EPS:
        return "tie"
    return "depends"


def stats_table(df, families, alpha: float = 0.05):
    import pandas as pd

    from ..stats import holm, signed_rank
    from ..stats.quality import holm_testable

    rows = []
    for key, hcol, *_ in METRICS:
        block = []
        for fam in families:
            sub = df[(df["family"] == fam) & df[f"d_{key}"].notna()]
            d = sub[f"d_{key}"]
            oc = sub.apply(lambda r: outcome(r, key), axis=1) if len(sub) else pd.Series([], dtype=object)
            x, y = list(sub[f"{key}_opt"]), list(sub[hcol])
            test = signed_rank(x, y) if len(sub) else None
            block.append(dict(family=fam, metric=key, n=len(sub),
                              wins=int((d > EPS).sum()), losses=int((d < -EPS).sum()),
                              ties=int((d.abs() <= EPS).sum()), depends_on_optimum=int((oc == "depends").sum()),
                              median_pp=float(d.median()) if len(d) else None,
                              mean_pp=float(d.mean()) if len(d) else None,
                              p=test.p_value if test else None))
        m = sum(1 for b in block if b["p"] is not None)
        testable = {b["family"]: b["p"] is not None and holm_testable(b["n"], m, Fraction(str(alpha))) for b in block}
        adj = holm({b["family"]: b["p"] for b in block if testable[b["family"]]}) if any(testable.values()) else {}
        for b in block:
            b["tested"] = testable[b["family"]]
            b["p_holm"] = float(adj[b["family"]]) if b["family"] in adj else None
            b["p"] = float(b["p"]) if b["tested"] else None
            rows.append(b)
    return pd.DataFrame(rows)


def _block(axes, ds, df, families, xlim, with_pent: bool):
    """One block of panels (one per family) for the logs ``ds``; ``with_pent``: P_ent shown."""
    import numpy as np

    metrics = [m for m in METRICS if with_pent or m[0] != "pent"]
    n_rows = len(ds)
    ypos = {d: n_rows - 1 - i for i, d in enumerate(ds["dataset"])}
    for ax, fam in zip(axes, families):
        sub = df[(df["family"] == fam) & df["dataset"].isin(ypos)]
        for y in ypos.values():
            ax.axhline(y, color=COL["grid"], lw=0.5, zorder=0)
        ax.axvline(0, color=COL["ink2"], lw=0.7, zorder=1)
        for key, _, _, color, marker, dy in metrics:
            dy = dy if with_pent else 0.0
            for _, r in sub.iterrows():
                v, lo, hi = r[f"d_{key}"], r[f"d_{key}_lo"], r[f"d_{key}_hi"]
                if np.isnan(v):
                    continue
                y = ypos[r["dataset"]] + dy
                if hi - lo > 1e-6:
                    ax.plot([max(lo, xlim[0]), min(hi, xlim[1])], [y, y], color=color, lw=1.6, alpha=0.45,
                            solid_capstyle="round", zorder=2)
                if v < xlim[0] or v > xlim[1]:
                    # a whole triangle on the edge of the axis, pointing outwards, and the value
                    # next to it on the same line (on white, over the grid line and the range bar)
                    left = v < xlim[0]
                    xe = xlim[0] if left else xlim[1]
                    text = number_text(v, 0, sign=True)
                    if key == "pent" and r["pent_opt"] == 0:
                        text += " ($P_{ent}$ = 0)"
                    ax.plot(xe, y, marker="<" if left else ">", ms=4.2, color=color, mec="white", mew=0.5,
                            zorder=4, clip_on=False)
                    # the value just below its line, so that the range bar on the line stays visible
                    ax.annotate(text, (xe, y), xytext=(4.5 if left else -4.5, -2.2),
                                textcoords="offset points", va="top", ha="left" if left else "right",
                                fontsize=6, color=color, zorder=4,
                                bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none"})
                else:
                    ax.plot(v, y, marker=marker, ms=4.2, color=color, mec="white", mew=0.5, zorder=3)

        def med(col):
            s = sub[col].dropna()
            return number_text(s.median(), 0, sign=True) if len(s) else "n/a"
        head = f"median Δfit {med('d_fit')}" + (f" · Δ$P_{{ent}}$ {med('d_pent')}" if with_pent else "")
        ax.set_title(fam, pad=13, fontweight="bold")
        ax.text(0.5, 1.012, head, transform=ax.transAxes, ha="center", va="bottom", fontsize=6, color=COL["ink2"])
        ax.set_xlim(*xlim)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(list(ypos.values()))
    axes[0].set_yticklabels([row_label(r) for _, r in ds.iterrows()])
    axes[0].set_ylim(-0.6, n_rows - 0.4)


def _upper(values, base: float) -> float:
    """Right end of the axis: ``base``, or the largest value rounded up to ten with a margin."""
    vals = [v for v in values if v == v]
    return max(base, 10 * math.ceil((max(vals) + 3) / 10)) if vals else base


def plot(ds, df, families, xlim, out, split: bool = True):
    """One block of panels, or with ``split`` two: (a) the logs with P_ent, (b) the others
    (fitness only, on an axis wide enough for all of their values, so that no value of (b)
    lies outside it). The panels of both blocks share their columns."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.text import Text

    apply_style()
    has_pent = set(df.loc[df["d_pent"].notna(), "dataset"])
    blocks = [(ds, True, tuple(xlim), None)]
    if split and has_pent and len(has_pent) < len(ds):
        a = ds[ds["dataset"].isin(has_pent)].reset_index(drop=True)
        b = ds[~ds["dataset"].isin(has_pent)].reset_index(drop=True)
        xb = (xlim[0], _upper(df.loc[df["dataset"].isin(b["dataset"]), "d_fit"], xlim[1]))
        blocks = [(a, True, tuple(xlim), f"(a) {len(a)} logs with $P_{{ent}}$"),
                  (b, False, xb, f"(b) {len(b)} logs for which $P_{{ent}}$ is not computed")]
    # layout in inches: left margin from the widest row label, rows of 0.235 in
    fig = plt.figure(figsize=(WIDTH_FULL, 1.0))
    renderer = fig.canvas.get_renderer()
    size = plt.rcParams["ytick.labelsize"]
    label_w = max((Text(0, 0, row_label(r), fontsize=size, figure=fig).get_window_extent(renderer).width
                   for _, r in ds.iterrows()), default=0.0) / fig.dpi          # no rows: an empty figure
    LEGEND, BLOCK_TITLE, TITLES, TICKS, XLABEL, GAP = 0.28, 0.24, 0.36, 0.26, 0.26, 0.10
    left, right, wgap = label_w + 0.10, 0.04, 0.14
    heights = [0.235 * len(blk[0]) + 0.12 for blk in blocks]
    total = LEGEND + sum((BLOCK_TITLE if blk[3] else 0) + TITLES + h + TICKS for blk, h in zip(blocks, heights)) \
        + GAP * (len(blocks) - 1) + XLABEL
    fig.set_size_inches(WIDTH_FULL, total)
    pw = (WIDTH_FULL - left - right - wgap * (len(families) - 1)) / len(families)
    top = total - LEGEND
    for (rows, with_pent, xl, title), h in zip(blocks, heights):
        if title:
            fig.text(0.004, (top - BLOCK_TITLE / 2) / total, title, ha="left", va="center", fontsize=8)
            top -= BLOCK_TITLE
        top -= TITLES
        axes = []
        for j in range(len(families)):
            rect = ((left + j * (pw + wgap)) / WIDTH_FULL, (top - h) / total, pw / WIDTH_FULL, h / total)
            axes.append(fig.add_axes(rect, sharey=axes[0] if axes else None))
        for ax in axes[1:]:
            ax.tick_params(labelleft=False)
        _block(axes, rows, df, families, xl, with_pent)
        top -= h + TICKS + GAP
    fig.text(0.5 + left / WIDTH_FULL / 2, 0.30 * XLABEL / total, "optimal DFG minus heuristic DFG at the heuristic's edge "
             "budget [pp]", ha="center", va="bottom", fontsize=8)
    handles = [Line2D([], [], ls="", marker=m, color=c, mec="white", ms=5, label=lab) for _, _, lab, c, m, _ in METRICS]
    handles.append(Line2D([], [], color=COL["muted"], lw=1.6, alpha=0.6, label="range over the optima found"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    return save(fig, out)


def make(data_dir, out, families=FAMILIES, xlim=(-15.0, 45.0), strict=False, report=print):
    inp = quality(load_checked(data_dir, strict, report))
    if inp.equal_budget is None:
        raise FileNotFoundError("equal_budget.csv is missing")
    df = deltas(inp, families, report)
    ds = inp.datasets[inp.datasets["dataset"].isin(df["dataset"])].reset_index(drop=True)
    missing = df[df["d_pent"].isna()][["dataset", "family"]]
    if len(missing):
        logs = sorted(set(missing["dataset"]))
        report(f"P_ent not computed on {len(logs)} logs ({len(missing)} heuristic models): " + ", ".join(logs))
    files = plot(ds, df, families, xlim, out)
    st = stats_table(df, families)
    path = str(out) + "_stats.csv"
    st.to_csv(path, index=False)
    return files, path, st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--xlim", default="-15,45")
    ap.add_argument("--strict", action="store_true", help="stop on warnings too (verify gate)")
    a = ap.parse_args(argv)
    _, _, st = make(a.data, a.out, a.families.split(","), tuple(float(x) for x in a.xlim.split(",")), a.strict)
    print(st.to_string(index=False))


if __name__ == "__main__":
    main()
