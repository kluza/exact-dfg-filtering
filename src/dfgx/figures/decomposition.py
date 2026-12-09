"""Decomposition figure per log: heuristic H → OPT(k_H) → OPT(k*) (the knee DFG; in the article
the knee k*_3 of the main window).

The total difference splits into two terms:

    F(OPT(k*)) − F(H) = [F(OPT(k*)) − F(OPT(k_H))] + [F(OPT(k_H)) − F(H)]
          total                 budget shift              selection

Square: heuristic H; circle: exact model at the same size k_H (bar: range over its
alternative optima); triangle: the knee DFG OPT(k*) (bar: range over its optima, when
``models.csv`` has ``fitness_lo/hi`` or ``p_ent_lo/hi`` for OPT_knee). Solid segment:
selection; dashed: budget shift. Right margin: k_H | k*_3, with k*_3 from ``datasets.csv``.

``<out>_components.csv``: per log and family; the means add up (total = budget shift +
selection), the medians do not.

Caption template (EN): *Fitness of each heuristic H (squares), of the optimal DFG of the same
size k_H (circles) and of the knee DFG OPT(k*) (triangles). Solid segments: selection
F(OPT(k_H)) − F(H); dashed segments: budget shift F(OPT(k*)) − F(OPT(k_H)). Optimal DFGs:
canonical optimum, bars: range over the optima found. Right margin: k_H | k*. Panel headers:
means over the logs.*

usage: python -m dfgx.figures.decomposition --data DIR --out PATH [--metric fitness|p_ent]
"""
from __future__ import annotations

import argparse

from .inputs import load_checked, quality
from .style import COL, FAMILIES, WIDTH_FULL, apply_style, number_text, row_label, save

COLUMNS = {"fitness": ("fitness", "fit"), "p_ent": ("p_ent", "pent")}


def components(inp, families, metric):
    import numpy as np

    mcol, ocol = COLUMNS[metric]
    heur = inp.models[inp.models["model"].isin(families)][["dataset", "model", "k", mcol]]
    heur = heur.rename(columns={"model": "family", mcol: "F_H"})
    e = inp.equal_budget[["dataset", "family", f"{ocol}_opt", f"{ocol}_opt_lo", f"{ocol}_opt_hi"]]
    e = e.rename(columns={f"{ocol}_opt": "F_opt", f"{ocol}_opt_lo": "F_opt_lo", f"{ocol}_opt_hi": "F_opt_hi"})
    ref = inp.models[inp.models["model"] == "OPT_knee"].set_index("dataset")
    df = heur.merge(e, on=["dataset", "family"], how="left")
    df = df.merge(inp.datasets[["dataset", "k_star"]], on="dataset", how="left")
    df["F_ref"] = df["dataset"].map(ref[mcol]) if mcol in ref else np.nan
    for s in ("lo", "hi"):
        col = f"{mcol}_{s}"
        df[f"F_ref_{s}"] = df["dataset"].map(ref[col]) if col in ref else df["F_ref"]
        df[f"F_ref_{s}"] = df[f"F_ref_{s}"].fillna(df["F_ref"])
    df["selection_pp"] = 100 * (df["F_opt"] - df["F_H"])
    df["budget_shift_pp"] = 100 * (df["F_ref"] - df["F_opt"])
    df["total_pp"] = 100 * (df["F_ref"] - df["F_H"])
    return df


def plot(ds, df, families, out, metric):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    apply_style()
    n_rows = len(ds)
    fig, axes = plt.subplots(1, len(families), sharey=True, sharex=True,
                             figsize=(WIDTH_FULL, max(1.9, 0.62 + 0.235 * n_rows)), squeeze=False)
    axes = axes[0]
    ypos = {d: n_rows - 1 - i for i, d in enumerate(ds["dataset"])}
    for ax, fam in zip(axes, families):
        sub = df[df["family"] == fam]
        for y in ypos.values():
            ax.axhline(y, color=COL["grid"], lw=0.5, zorder=0)
        for _, r in sub.iterrows():
            y = ypos[r["dataset"]]
            has_opt, has_ref = not np.isnan(r["F_opt"]), not np.isnan(r["F_ref"])
            if has_opt:
                ax.plot([r["F_H"], r["F_opt"]], [y, y], color=COL["ink2"], lw=1.0, zorder=1)
                if r["F_opt_hi"] - r["F_opt_lo"] > 1e-6:
                    ax.plot([r["F_opt_lo"], r["F_opt_hi"]], [y, y], color=COL["fit"], lw=2.2, alpha=0.4,
                            solid_capstyle="round", zorder=2)
            y_r = y - 0.24 if has_opt else y      # second lane: the budget-shift segment never hides the selection one
            if has_ref and has_opt:
                ax.plot([r["F_opt"], r["F_opt"]], [y, y_r], color=COL["muted"], lw=0.5, zorder=1)
                ax.plot([r["F_opt"], r["F_ref"]], [y_r, y_r], color=COL["ink2"], lw=0.9, ls=(0, (2, 1.5)), zorder=1)
            if has_ref and r["F_ref_hi"] - r["F_ref_lo"] > 1e-6:
                ax.plot([r["F_ref_lo"], r["F_ref_hi"]], [y_r, y_r], color=COL["knee"], lw=2.2, alpha=0.4,
                        solid_capstyle="round", zorder=2)
            ax.plot(r["F_H"], y, "s", ms=4, color=COL["pent"], mec="white", mew=0.5, zorder=3)
            if has_opt:
                ax.plot(r["F_opt"], y, "o", ms=4.4, color=COL["fit"], mec="white", mew=0.5, zorder=4)
            if has_ref:
                ax.plot(r["F_ref"], y_r, "^", ms=4.6, color=COL["knee"], mec="white", mew=0.5, zorder=4)
            ax.text(1.02, y, f"{int(r['k'])}|{int(r['k_star'])}", transform=ax.get_yaxis_transform(), ha="left",
                    va="center", fontsize=5.8, color=COL["muted"], clip_on=False)
        full = sub.dropna(subset=["total_pp"])

        def mean(col):
            return number_text(full[col].mean(), 0, sign=True) + " pp" if len(full) else "n/a"
        ax.set_title(fam, pad=21, fontweight="bold")
        ax.text(0.5, 1.012, f"mean selection {mean('selection_pp')}\nmean budget shift {mean('budget_shift_pp')}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=6, color=COL["ink2"], linespacing=1.15)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(list(ypos.values()))
    axes[0].set_yticklabels([row_label(r) for _, r in ds.iterrows()])
    axes[0].set_ylim(-0.7, n_rows - 0.5)
    lo = np.nanmin(df[["F_H", "F_opt_lo", "F_ref_lo"]].values)
    axes[0].set_xlim(max(0, np.floor(lo * 10) / 10 - 0.02), 1.0)
    xlab = {"fitness": "trace fitness (DFG alignments)", "p_ent": "$P_{ent}$ (Entropia)"}[metric]
    fig.supxlabel(f"{xlab};  right margin: $k_H$ | $k^*_3$", fontsize=8, y=0.01)
    handles = [
        Line2D([], [], ls="", marker="s", color=COL["pent"], mec="white", ms=5, label="heuristic $H$"),
        Line2D([], [], ls="", marker="o", color=COL["fit"], mec="white", ms=5, label="OPT($k_H$), same size"),
        Line2D([], [], ls="", marker="^", color=COL["knee"], mec="white", ms=5, label="OPT($k^*_3$), knee DFG"),
        Line2D([], [], color=COL["ink2"], lw=1.0, label="selection"),
        Line2D([], [], color=COL["ink2"], lw=0.9, ls=(0, (2, 1.5)), label="budget shift"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=2.2)
    return save(fig, out)


def make(data_dir, out, families=FAMILIES, metric="fitness", strict=False, report=print):
    inp = quality(load_checked(data_dir, strict, report))
    if inp.equal_budget is None:
        raise FileNotFoundError("equal_budget.csv is missing")
    df = components(inp, families, metric).dropna(subset=["F_H"])
    if df.empty:
        raise ValueError(f"no heuristic with a value of {metric} in the figure inputs")
    ds = inp.datasets[inp.datasets["dataset"].isin(df["dataset"])].reset_index(drop=True)
    no_ref = sorted(df[df["F_ref"].isna()]["dataset"].unique())
    if no_ref:
        report("F(OPT(k*)) missing, only the selection is drawn: " + ", ".join(no_ref))
    files = plot(ds, df, families, out, metric)
    path = str(out) + "_components.csv"
    df.to_csv(path, index=False)
    return files, path, df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--metric", default="fitness", choices=sorted(COLUMNS))
    ap.add_argument("--strict", action="store_true", help="stop on warnings too (verify gate)")
    a = ap.parse_args(argv)
    _, _, df = make(a.data, a.out, a.families.split(","), a.metric, a.strict)
    full = df.dropna(subset=["total_pp"])
    print(full.groupby("family")[["budget_shift_pp", "selection_pp", "total_pp"]].agg(["mean", "count"]).round(2))


if __name__ == "__main__":
    main()
