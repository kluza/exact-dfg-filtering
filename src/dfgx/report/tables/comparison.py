"""Knee table (``tab:knee_comparison``): the knee DFGs OPT(k*_3) and OPT(k*_4) against each heuristic of [1].

One block per knee DFG (OKnee3: the main window, mean degree at most 3; OKnee4: the wide window, up
to 2(|V| - 1) edges) and in it one row per heuristic H over the real-life logs: the median size of
the knee DFG relative to H, (k* − k_H)/k_H; trace fitness: wins / ties / losses of the knee DFG, the
median difference knee DFG − H in percentage points, the matched-pairs rank-biserial correlation and
the exact two-sided Wilcoxon p after Holm's correction over all comparisons of the table (ten with
both knee DFGs, else the five of the one); Entropia precision on the logs that have it: wins / ties /
losses (reported without tests: with 7 logs no Wilcoxon test can survive Holm's correction).

Input of :func:`data`: the analyses of :func:`dfgx.stats.knee_comparisons` for fitness and precision (controls
OKnee3 and OKnee4) and the s11 values per log and slot (for the sizes).
"""
from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction

from ..cells import Cells
from ..latex import group_row, row, table

FILE = "table_knee_comparison"
LABEL = "tab:knee_comparison"
# knee model -> block title
CONTROLS = {"OKnee3": r"$\mathrm{OPT}(k^*_3)$, sparse knee (window up to mean degree 3)",
            "OKnee4": r"$\mathrm{OPT}(k^*_4)$, wide knee (window up to $2(|V|-1)$ edges)"}
HEURISTICS = ("G", "TWE", "TWE+G", "SMf", "SMf+G")
NCOLS = 7


def _f(x):
    return None if x is None else Fraction(x) if isinstance(x, str) else x


def _median(xs):
    s = sorted(xs)
    return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2 if s else None


def _comp(a: Mapping, h: str, p_holm: Fraction | None = None) -> dict | None:
    comp = next((c for c in a["comparisons"] if c["model"] == h), None)
    if not comp or not comp.get("n"):
        return None
    return {"n": comp["n"], "wins": comp["wins"], "ties": comp["ties"], "losses": comp["losses"],
            "median_difference": _f(comp.get("median_difference_exact")) if comp.get("median_difference_exact")
            is not None else comp["median_difference"],
            "r": comp.get("rank_biserial"),
            "p_holm": p_holm if p_holm is not None else _f(comp.get("p_holm_exact"))}


def data(fitness: Mapping, precision: Mapping, values: Mapping[str, Mapping]) -> dict:
    """``fitness``/``precision``: knee_comparisons results; ``values``: s11 values of the real-life logs."""
    # Holm over all comparisons of both knee DFGs where knee_comparisons computed it, else over the five of each
    holm_all = {(r["control"], r["model"]): _f(r["p_holm_all_exact"])
                for r in fitness.get("holm_all", {}).get("comparisons", [])}
    blocks = []
    for control in CONTROLS:
        if control not in fitness["analyses"]:
            continue
        fa, pa = fitness["analyses"][control], precision["analyses"].get(control, {"comparisons": [], "logs": []})
        rows = []
        for h in HEURISTICS:
            sizes = [Fraction(v[control]["k"] - v[h]["k"], v[h]["k"]) for v in values.values()
                     if control in v and h in v]
            rows.append({"model": h, "size": _median(sizes), "smaller": sum(1 for x in sizes if x < 0),
                         "n": len(sizes), "fitness": _comp(fa, h, holm_all.get((control, h))),
                         "p_ent": _comp(pa, h)})
        blocks.append({"control": control, "rows": rows, "n_logs": len(fa["logs"]),
                       "n_prec": len(pa["logs"])})
    return {"blocks": blocks, "holm_over": len(holm_all) if holm_all else len(HEURISTICS),
            "n_logs": max((b["n_logs"] for b in blocks), default=0),
            "n_prec": max((b["n_prec"] for b in blocks), default=0)}


def _wtl(c: Cells, p: str) -> str:
    if c.get(p) is None:
        return "---"
    return c.num(f"{p}/wins", "integer") + "/" + c.num(f"{p}/ties", "integer") + "/" + c.num(f"{p}/losses", "integer")


def _row(c: Cells, b: int, i: int) -> str:
    p = f"blocks/{b}/rows/{i}"
    f = f"{p}/fitness"
    fit = ["---"] * 4 if c.get(f) is None else [
        _wtl(c, f), c.num(f"{f}/median_difference", "pp", places=0), c.num(f"{f}/r", "signed", places=2),
        c.num(f"{f}/p_holm", "pvalue")]
    return row([c.lit(c.get(f"{p}/model")), c.num(f"{p}/size", "percent", places=0, sign=True), *fit,
                _wtl(c, f"{p}/p_ent")])


def render(c: Cells) -> str:
    header = [c.lit(r"& & \multicolumn{4}{c}{\textbf{Trace fitness}, ") + c.num("n_logs", "integer")
              + c.lit(r" logs} & $P_{\text{ent}}$, ") + c.num("n_prec", "integer") + c.lit(r" logs \\"),
              c.lit(r"\cmidrule(lr){3-6} \cmidrule(lr){7-7}"),
              c.lit(r"\textbf{Heuristic} $H$ & $\tilde\Delta k$ & W/T/L & $\tilde\Delta F$ & $r_{\text{rb}}$ & "
                    r"$p_{\text{Holm}}$ & W/T/L \\")]
    caption = (c.lit(
        r"Knee DFGs against the heuristics of~\cite{chapelacampa2022efficient} on the real-life logs: "
        r"$\mathrm{OPT}(k^*_3)$, the sparse knee (window up to mean degree 3), and $\mathrm{OPT}(k^*_4)$, the wide knee "
        r"(window up to $2(|V|-1)$ edges). $\tilde\Delta k$: median size of the knee DFG relative to $H$, "
        r"$(k^* - k_H)/k_H$; W/T/L: logs on which the knee DFG is better, equal or worse; $\tilde\Delta F$: median of "
        r"the knee DFG minus $H$, in percentage points; $r_{\text{rb}}$: matched-pairs rank-biserial correlation; "
        r"$p_{\text{Holm}}$: exact two-sided Wilcoxon signed-rank test, Holm-corrected over the ")
        + c.num("holm_over", "integer")
        + c.lit(r" comparisons of the table. $P_{\text{ent}}$ is reported without tests."))
    body = []
    for b, block in enumerate(c.get("blocks")):
        if b:
            body.append(r"\midrule")
        body.append(group_row(c.lit(CONTROLS[block["control"]]), NCOLS))
        body += [_row(c, b, i) for i in range(len(block["rows"]))]
    return table(FILE, LABEL, caption, "lrrrrrr", header, body, wide=False)
