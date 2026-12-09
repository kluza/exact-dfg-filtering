"""Box plots of the pairs of the comparison of the knee DFGs OPT(k*_3) (main window, mean degree at
most 3) and OPT(k*_4) (wide window, up to 2(|V| - 1) edges) with each heuristic of [1] on the
real-life logs, in three panels: edges (k − k_H)/k_H [%], retained weight (W − W_H)/W_full
[pp] and fitness F − F_H [pp]. One box per (heuristic, knee DFG) over the logs: quartiles,
whiskers from the minimum to the maximum, the median as a line and written above the box,
every log as a point. Edges are relative to the heuristic's own size (the logs differ by two
orders of magnitude in |E|); weight is relative to W_full, like the coverage of the fronts;
fitness is already a share. ``*_stats.csv`` has n, the quartiles, the extremes and the wins /
ties / losses of the control per box.

Caption template (EN): *Knee DFGs OPT(k*_3) and OPT(k*_4) against the heuristics of [1] on the 13
real-life logs: difference in edges (relative to the heuristic), in retained weight
(share of W_full) and in fitness. Boxes: quartiles; whiskers: minimum to maximum; numbers:
medians; points: logs.*

usage: python -m dfgx.figures.knee_box --data DIR --out PATH
"""
from __future__ import annotations

import argparse

from .inputs import load_checked, quality
from .style import COL, FAMILIES, WIDTH_FULL, apply_style, number_text, save

# knee DFG -> (label, colour, offset of its box from the heuristic's position); a knee DFG missing
# from the inputs is left out
CONTROLS = {"OPT_knee": ("OPT($k^*_3$)", COL["knee"], -0.2), "OPT_knee4": ("OPT($k^*_4$)", COL["knee4"], 0.2)}
METRICS = (("edges", "edges: $(k - k_H)\\,/\\,k_H$ [%]"),
           ("weight", "weight: $(W - W_H)\\,/\\,W_{full}$ [pp]"),
           ("fitness", "fitness: $F - F_H$ [pp]"))
EPS = 1e-9


def differences(inp, report=print):
    """One row per (log, control, heuristic) with the three differences (NaN where unknown)."""
    import pandas as pd

    m = inp.models.set_index(["dataset", "model"])
    w_full = inp.datasets.set_index("dataset")["W_full"]
    rows = []
    for log in inp.datasets["dataset"]:
        for ctrl in CONTROLS:
            for fam in FAMILIES:
                if (log, ctrl) not in m.index or (log, fam) not in m.index:
                    continue
                c, h = m.loc[(log, ctrl)], m.loc[(log, fam)]
                rows.append({"dataset": log, "control": ctrl, "family": fam,
                             "edges": 100 * (c["k"] - h["k"]) / h["k"],
                             "weight": 100 * (c["W"] - h["W"]) / w_full[log],
                             "fitness": 100 * (c["fitness"] - h["fitness"])})
    df = pd.DataFrame(rows)
    no_fit = sorted(df[df["fitness"].isna()]["dataset"].unique()) if len(df) else []
    if no_fit:
        report("fitness missing (left out of the fitness panel): " + ", ".join(no_fit))
    return df


def stats_table(df):
    import pandas as pd

    rows = []
    for key, _ in METRICS:
        for fam in FAMILIES:
            for ctrl in CONTROLS:
                d = df[(df["family"] == fam) & (df["control"] == ctrl)][key].dropna()
                if not len(d):
                    continue
                rows.append({"metric": key, "family": fam, "control": ctrl, "n": len(d), "median": d.median(),
                             "q1": d.quantile(0.25), "q3": d.quantile(0.75), "min": d.min(), "max": d.max(),
                             "wins": int((d > EPS).sum()), "ties": int((d.abs() <= EPS).sum()),
                             "losses": int((d < -EPS).sum())})
    return pd.DataFrame(rows)


def signed(v: float) -> str:
    """The median written over a box: whole percent or percentage points, as in the text."""
    return number_text(v, 0, sign=True)


def plot(df, out):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    apply_style()
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(WIDTH_FULL, 5.6), sharex=True)
    for ax, (key, label) in zip(axes, METRICS):
        lo, hi = 0.0, 0.0
        for i, fam in enumerate(FAMILIES):
            for ctrl, (_, col, off) in CONTROLS.items():
                d = df[(df["family"] == fam) & (df["control"] == ctrl)][key].dropna().to_numpy()
                if not len(d):
                    continue
                x = i + off
                ax.boxplot([d], positions=[x], widths=0.34, patch_artist=True, showfliers=False, whis=(0, 100),
                           medianprops={"color": COL["ink"], "lw": 1.4},
                           boxprops={"facecolor": col, "alpha": 0.25, "edgecolor": col, "lw": 1.0},
                           whiskerprops={"color": col, "lw": 1.0}, capprops={"color": col, "lw": 1.0})
                jit = (np.arange(len(d)) / max(len(d) - 1, 1) - 0.5) * 0.12
                ax.scatter(x + jit, d, s=12, color=col, edgecolor="white", linewidth=0.5, zorder=3)
                ax.text(x, d.max(), signed(float(np.median(d))) + "\n", ha="center", va="bottom", fontsize=6,
                        color=COL["ink2"], linespacing=0.9)
                lo, hi = min(lo, float(d.min())), max(hi, float(d.max()))
        ax.axhline(0, color=COL["ink2"], lw=0.7, zorder=1)
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.22 * (hi - lo))
        ax.set_ylabel(label, fontsize=7)
        ax.yaxis.grid(True, color=COL["grid"], lw=0.5)
        ax.set_axisbelow(True)
    axes[-1].set_xticks(range(len(FAMILIES)))
    axes[-1].set_xticklabels([f"vs {f}" for f in FAMILIES])
    shown = [c for c in CONTROLS if (df["control"] == c).any()]
    fig.legend(handles=[Line2D([], [], ls="", marker="s", ms=7, color=CONTROLS[c][1], alpha=0.6, label=CONTROLS[c][0])
                        for c in shown],
               loc="upper center", frameon=False, ncol=len(shown), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    return save(fig, out)


def make(data_dir, out, strict=False, report=print):
    inp = quality(load_checked(data_dir, strict, report))
    df = differences(inp, report)
    if not len(df):
        raise ValueError("no pairs of an exact model and a heuristic in the inputs")
    files = plot(df, out)
    st = stats_table(df)
    path = str(out) + "_stats.csv"
    st.to_csv(path, index=False)
    return files, path, st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strict", action="store_true", help="stop on warnings too (verify gate)")
    a = ap.parse_args(argv)
    make(a.data, a.out, a.strict)


if __name__ == "__main__":
    main()
