"""Front table (``tab:pareto_summary``): the exact front and its two knees.

Per dataset: |V|, |E| (without self-loops), k_min and the knees k*_3 (main window, mean degree at
most 3) and k*_4 (wide window, up to 2(|V| - 1) edges) with their retained weight W*(k)/W_full;
the number of budgets of the two windows and the number of budgets the bisection over the gains
needs for the same knees (:func:`dfgx.frontier.knee_bisection`; it must find the Kneedle knee, else
the table stops); the frontier time over each window (the sum of the solve times of its budgets:
the lexicographic solve at k_min and the fixed-budget solves, single runs of stage s05) and the
time of the solves the bisection needs ("---" without times).
Summary rows for the real-life logs: medians and totals. The data also keep, per knee, Δk = k* −
k_min, Δk/k_min, the position in the window and the prominence (the largest W~ − k~ of Kneedle in
the window, both axes normalised to [0, 1]) with their summaries (the text numbers).

Input of :func:`data`: :class:`dfgx.frontier.FrontInfo` per dataset (the front must
reach the end of the wide window) and optionally the solve time per budget.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

from ...frontier.knee import _difference, knee_bisection
from ...frontier.windows import FrontInfo, knee, window_end
from ..cells import Cells
from ..datasets import ordered
from ..latex import bold, row, table
from .common import dataset_fields, describe, grouped_body, label

FILE = "table_pareto_summary"
LABEL = "tab:pareto_summary"
STATS = ("dk", "dk_rel", "prominence")
WINDOWS = ("main", "wide")              # k*_3, k*_4
SUFFIX = {"main": "", "wide": "4"}      # field names: k_star, k_star4, ...


def prominence(f: FrontInfo, k_end: int) -> Fraction:
    """The largest W~ − k~ over the window (Kneedle's difference curve; the value at the knee)."""
    n = k_end - f.k_min + 1
    return max(_difference(f.ks[:n], f.Ws[:n]))


def _window(f: FrontInfo, t: Mapping[int, float], window: str) -> dict:
    """The knee of one window with its cost: all budgets, and the budgets of the bisection."""
    s = SUFFIX[window]
    k_end, k_star = window_end(f, window), knee(f, window)
    if k_star is None:
        raise ValueError(f"{f.name}: no knee in the {window} window")
    W = dict(zip(f.ks, f.Ws))
    k_bis, used = knee_bisection(W.__getitem__, f.k_min, k_end)
    if k_bis != k_star:
        raise ValueError(f"{f.name}: bisection gives {k_bis}, Kneedle {k_star} in the {window} window")
    window_t = [t.get(k) for k in range(f.k_min, k_end + 1)]
    bis_t = [t.get(k) for k in used]
    return {f"k_max{s}": k_end, f"points{s}": k_end - f.k_min + 1, f"k_star{s}": k_star,
            f"cov_star{s}": Fraction(W[k_star], f.w_full), f"dk{s}": k_star - f.k_min,
            f"dk_rel{s}": Fraction(k_star - f.k_min, f.k_min),
            f"position{s}": Fraction(k_star - f.k_min, k_end - f.k_min), f"prominence{s}": prominence(f, k_end),
            f"bisection{s}": len(used),
            f"time{s}": sum(window_t) if window_t and None not in window_t else None,
            f"time_bisection{s}": sum(bis_t) if bis_t and None not in bis_t else None,
            f"time_median{s}": _median(window_t) if window_t and None not in window_t else None,
            f"time_max{s}": max(window_t) if window_t and None not in window_t else None}


def data(fronts: Sequence[FrontInfo], times: Mapping[str, Mapping[int, float]] | None = None) -> dict:
    """``times``: per dataset the solve time of W*(k) per budget k (seconds; s05)."""
    by_key = {f.name: f for f in fronts}
    rows = []
    for key in ordered(by_key):
        f = by_key[key]
        t = (times or {}).get(key) or {}
        row_ = {**dataset_fields(key), "n_vertices": f.V, "n_edges": f.E, "k_min": f.k_min,
                "cov_min": Fraction(dict(zip(f.ks, f.Ws))[f.k_min], f.w_full)}
        for w in WINDOWS:
            row_.update(_window(f, t, w))
        rows.append(row_)
    real = [r for r in rows if r["group"] == "real"]
    out = {"windows": list(WINDOWS), "detector": "kneedle", "rows": rows, "n_real": len(real)}
    for w in WINDOWS:
        s = SUFFIX[w]
        out[f"summary{s}"] = ({st: describe([r[st + s] for r in real]) for st in STATS} if len(real) > 1 else None)
        times_real = [r["time" + s] for r in real if r["time" + s] is not None]
        bis_real = [r["time_bisection" + s] for r in real if r["time_bisection" + s] is not None]
        out[f"time_median{s}"] = _median(times_real) if times_real else None
        out[f"time_bisection_median{s}"] = _median(bis_real) if bis_real else None
        out[f"points_real{s}"] = sum(r["points" + s] for r in real)
        out[f"bisection_real{s}"] = sum(r["bisection" + s] for r in real)
        out[f"cov_median{s}"] = _median([r["cov_star" + s] for r in real]) if real else None
    out["cov_min_median"] = _median([r["cov_min"] for r in real]) if real else None
    return out


def _median(xs):
    s = sorted(xs)
    return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2 if s else None


def _pair(c: Cells, p: str, field: str, kind: str = "integer", **options) -> str:
    return c.num(f"{p}/{field}", kind, **options) + " / " + c.num(f"{p}/{field}4", kind, **options)


def _row(c: Cells, i: int) -> str:
    p = f"rows/{i}"
    return row([label(c, f"{p}/label"), c.num(f"{p}/n_vertices", "integer"), c.num(f"{p}/n_edges", "integer"),
                c.num(f"{p}/k_min", "integer") + " (" + c.num(f"{p}/cov_min", "percent", places=0) + ")",
                bold(c.num(f"{p}/k_star", "integer")) + " (" + c.num(f"{p}/cov_star", "percent", places=0) + ")",
                bold(c.num(f"{p}/k_star4", "integer")) + " (" + c.num(f"{p}/cov_star4", "percent", places=0) + ")",
                _pair(c, p, "points"), _pair(c, p, "bisection"), _pair(c, p, "time", "sig", digits=2),
                _pair(c, p, "time_bisection", "sig", digits=2)])


def _summary_rows(c: Cells) -> list[str]:
    if not c.get("n_real"):
        return []
    n = c.num("n_real", "integer")
    med = [c.lit(r"\textbf{Median}"), "", "", "(" + c.num("cov_min_median", "percent", places=0) + ")",
           "(" + c.num("cov_median", "percent", places=0) + ")", "(" + c.num("cov_median4", "percent", places=0) + ")",
           "", "", c.num("time_median", "sig", digits=2) + " / " + c.num("time_median4", "sig", digits=2),
           c.num("time_bisection_median", "sig", digits=2) + " / "
           + c.num("time_bisection_median4", "sig", digits=2)]
    tot = [r"\textbf{Total} ($N = " + n + "$)", "", "", "", "", "",
           c.num("points_real", "integer") + " / " + c.num("points_real4", "integer"),
           c.num("bisection_real", "integer") + " / " + c.num("bisection_real4", "integer"), "", ""]
    return [r"\midrule", row(med), row(tot)]


def render(c: Cells) -> str:
    header = [r"& & & & & & \multicolumn{2}{c}{\textbf{Budgets solved}} & \multicolumn{2}{c}{\textbf{Time (s)}} \\",
              r"\cmidrule(lr){7-8} \cmidrule(lr){9-10}",
              c.lit(r"\textbf{Dataset} & $|V|$ & $|E|$ & $k_{\min}$ (ret.) & $k^*_3$ (ret.) & $k^*_4$ (ret.) & "
                    r"window & bisection & window & bisection \\")]
    caption = (r"The exact frontier and its knees (Kneedle): the sparse knee $k^*_3$ in the window $[k_{\min}, k^{(3)}_{\max}]$ with "
               r"$k^{(3)}_{\max} = \min(|E|, \max(\lfloor 1.5|V| \rfloor, k_{\min} + 5))$ (mean degree at most 3) and "
               r"the wide knee $k^*_4$ in the window $[k_{\min}, k^{(4)}_{\max}]$ with $k^{(4)}_{\max} = \min(|E|, 2(|V|-1))$. ret.: retained weight $W^*(k)/W_{\text{full}}$. "
               r"\textbf{Budgets solved}: fixed-budget solves for the whole window and for the bisection, which finds the "
               r"same knee; \textbf{Time}: total time of these solves (single runs). Pairs: $k^*_3$ / $k^*_4$. Summary "
               r"rows over the real-life logs.")
    body = grouped_body(c, 10, _row) + _summary_rows(c)
    return table(FILE, LABEL, c.lit(caption), "lrrrrrrrrr", header, body, wide=True)
