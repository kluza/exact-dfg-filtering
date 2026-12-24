"""Equal-size table (``tab:equal_size``): the optimal DFG of the same size against each heuristic of [1].

One row per heuristic H over the real-life logs, OPT(k_H) against H: trace fitness, wins /
ties / losses of OPT(k_H), the median difference in percentage points, the matched-pairs
rank-biserial correlation and the exact two-sided Wilcoxon p after Holm's correction over the
five heuristics; Entropia precision on the logs that have it: wins / ties / losses and the
median difference (described only: with 7 logs no Wilcoxon test can survive Holm's correction);
and the median relative weight gap (W*(k_H) − W_H)/W*(k_H).

Input of :func:`data`: :func:`dfgx.stats.quality.equal_budget_stats` (fitness and precision) and
the median weight gaps per family (s11).
"""
from __future__ import annotations

from collections.abc import Mapping

from ..cells import Cells
from ..latex import row, table

FILE = "table_equal_size"
LABEL = "tab:equal_size"
HEURISTICS = ("G", "TWE", "TWE+G", "SMf", "SMf+G")


def _cells(v: Mapping | None) -> dict | None:
    if not v or not v.get("n"):
        return None
    return {q: v.get(q) for q in ("n", "wins", "ties", "losses", "depends_on_optimum", "median_difference",
                                  "rank_biserial", "p_holm")}


def data(stats: Mapping, weight_gaps: Mapping) -> dict:
    fit, prec = stats["fitness"], stats.get("p_ent") or {"families": {}}
    rows = [{"model": h, "fitness": _cells(fit["families"].get(h)), "p_ent": _cells(prec["families"].get(h)),
             "w_gap": weight_gaps.get(h)} for h in HEURISTICS]
    n_fit = max((r["fitness"]["n"] for r in rows if r["fitness"]), default=0)
    n_prec = max((r["p_ent"]["n"] for r in rows if r["p_ent"]), default=0)
    return {"rows": rows, "n_logs": n_fit, "n_prec": n_prec}


def _wtl(c: Cells, p: str) -> str:
    return c.num(f"{p}/wins", "integer") + "/" + c.num(f"{p}/ties", "integer") + "/" + c.num(f"{p}/losses", "integer")


def _row(c: Cells, i: int) -> str:
    p = f"rows/{i}"
    f, q = f"{p}/fitness", f"{p}/p_ent"
    fit = ["---"] * 4 if c.get(f) is None else [
        _wtl(c, f), c.num(f"{f}/median_difference", "pp", places=0), c.num(f"{f}/rank_biserial", "signed", places=2),
        c.num(f"{f}/p_holm", "pvalue")]
    prec = ["---"] * 2 if c.get(q) is None else [_wtl(c, q), c.num(f"{q}/median_difference", "pp", places=0)]
    return row([c.lit(c.get(f"{p}/model")), c.num(f"{p}/w_gap", "percent", places=0), *fit, *prec])


def render(c: Cells) -> str:
    header = [c.lit(r"& & \multicolumn{4}{c}{Trace fitness, ") + c.num("n_logs", "integer")
              + c.lit(r" logs} & \multicolumn{2}{c}{$P_{\text{ent}}$, ") + c.num("n_prec", "integer")
              + c.lit(r" logs} \\"),
              c.lit(r"\cmidrule(lr){3-6} \cmidrule(lr){7-8}"),
              c.lit(r"Heuristic $H$ & $\operatorname{gap}_W$ & $+/=/-$ & $\tilde\Delta F$ & $r_{\text{rb}}$ & "
                    r"$p_{\text{Holm}}$ & $+/=/-$ & $\tilde\Delta P$ \\")]
    caption = c.lit(
        r"Optimal DFGs of the same size, $\mathrm{OPT}(k_H)$, against the heuristics of~\cite{chapelacampa2022efficient} "
        r"on the real-life logs. $\operatorname{gap}_W$: median selection loss of $H$, $(W^*(k_H) - W_H)/W^*(k_H)$; $+/=/-$: numbers of logs on "
        r"which $\mathrm{OPT}(k_H)$ is better ($+$), tied ($=$) or worse ($-$); $\tilde\Delta F$, $\tilde\Delta P$: median of "
        r"$\mathrm{OPT}(k_H)$ minus $H$, in percentage points; $r_{\text{rb}}$: matched-pairs rank-biserial correlation; "
        r"$p_{\text{Holm}}$: Holm-corrected $p$-value of the exact two-sided Wilcoxon signed-rank test "
        r"(Section~\ref{sec:setup_stats}).")
    body = [_row(c, i) for i in range(len(c.get("rows")))]
    return table(FILE, LABEL, caption, "lrrrrrrr", header, body, wide=False, font="footnotesize")
