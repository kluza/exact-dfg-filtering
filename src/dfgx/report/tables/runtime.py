"""Runtime table (``tab:runtime_benchmark``): solve times of the exact model (stage s13) and the LP
bounds of the minimum-size model (stage s04).

Per real-life log, with the degree cuts and gap 0 (the setting of every result in the
article), the median time of ``Highs.run()`` over the timed runs, in milliseconds (the largest
standard deviation, relative to its mean, is given in the caption; the speed-up of the cuts uses
the same medians): the lexicographic model
for k_min (objective Λ); the two-stage alternative, its first stage (fewest edges, objective
Σx), and the fixed budget k_min as its second stage, and their sum; the fixed budget at the
knee k*; the speed-up of the degree cuts (sum of the median times of the distinct problems
Λ, k_min and k* without the cuts over the sum with them, a budget equal to another one counted
once; "≥" when a run without the cuts reached the time limit); and the gap of the LP relaxation
of the minimum-size model in edges, k_min − LP bound, without and with the degree cuts (below 1,
the bound rounds up to k_min).

The caption explains "(n = …)" only when a cell has fewer timed runs, and "≥" of the speed-up
only when a run without the cuts reached the time limit.

Input of :func:`data`: the rows of ``summary.csv`` of s13 (with numbers), its ``speedup`` and
``settings``, and per log k_min and the two LP bounds (s04).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..cells import Cells
from ..datasets import DATASETS, ordered
from ..latex import row, table
from .common import lp_gap_edges

FILE = "table_runtime"
LABEL = "tab:runtime_benchmark"
PROBLEMS = ("lex", "minsize", "kmin", "knee")
TIMES = ("lex", "minsize", "kmin", "two_stage", "knee")


def _ms(v):
    """Seconds (a string of ``summary.csv``) to milliseconds."""
    return None if v in (None, "") else float(v) * 1000


def data(summary: Sequence[Mapping], speedup: Mapping, settings: Mapping, kmin: Mapping[str, Mapping]) -> dict:
    by = {(s["dataset"], s["problem"], str(s["cuts"]) == "True", float(s["gap"])): s for s in summary}
    keys = {s["dataset"] for s in summary if DATASETS[s["dataset"]].group == "real"}
    keys |= {k for k in kmin if DATASETS[k].group == "real"}
    rows = []
    for key in ordered(keys):
        cells = {}
        for p in PROBLEMS:
            s = by.get((key, p, True, 0.0))
            cells[p] = None if s is None else {"median": _ms(s["median"]), "mean": _ms(s["mean"]), "sd": _ms(s["sd"]),
                                               "n": int(s["n"]), "censored": str(s["censored"]) == "True"}
        a, b = cells["minsize"], cells["kmin"]
        cells["two_stage"] = None if a is None or b is None else {
            "median": a["median"] + b["median"], "mean": None, "sd": None, "n": min(a["n"], b["n"]),
            "censored": a["censored"] or b["censored"]}
        sp = speedup.get("per_dataset", {}).get(key)
        km = kmin.get(key) or {}
        k = int(km["k_min"]) if km.get("k_min") not in (None, "") else None
        rows.append({"key": key, "label": DATASETS[key].label, **cells,
                     "speedup": None if not sp or sp["speedup"] is None else
                     {"value": sp["speedup"], "censored": bool(sp["censored"])},
                     "lp_gap_nocuts": None if k is None else lp_gap_edges(k, km.get("lp_bound_nocuts")),
                     "lp_gap_cuts": None if k is None else lp_gap_edges(k, km.get("lp_bound_cuts"))})
    cv = [r[p]["sd"] / r[p]["mean"] for r in rows for p in PROBLEMS
          if r[p] is not None and r[p]["mean"] and r[p]["sd"] is not None and not r[p]["censored"]]
    reps = int(settings.get("reps", 0) or 0)
    short = any(r[p] is not None and r[p]["n"] < reps and not r[p]["censored"] for r in rows for p in PROBLEMS)
    order = {r["key"]: i for i, r in enumerate(rows)}
    censored = sorted(({"key": s["dataset"], "label": DATASETS[s["dataset"]].label, "problem": s["problem"]}
                       for s in summary if s["dataset"] in order and s["problem"] in PROBLEMS
                       and str(s["cuts"]) == "False" and float(s["gap"]) == 0.0 and str(s["censored"]) == "True"),
                      key=lambda x: (order[x["key"]], PROBLEMS.index(x["problem"])))
    limit = settings.get("time_limit")
    solver = settings.get("solver") or {}
    return {"rows": rows, "cv_max": max(cv) if cv else None,
            "reps": reps, "warmup": int(settings.get("warmup", 0) or 0), "short": short,
            "censored_without_cuts": censored, "time_limit": None if limit is None else float(limit),
            "threads": int(solver.get("threads", 1)), "highs": str(settings.get("highs", "---"))}


def _time(c: Cells, p: str) -> str:
    v = c.get(p)
    if v is None:
        return c.num(p, "decimal", places=0)
    prefix = r"$\geq$\," if v["censored"] else ""
    text = c.num(f"{p}/median", "decimal", places=0, prefix=prefix)
    if v["n"] < c.get("reps") and not v["censored"]:
        text += r" {\scriptsize($n$ = " + c.num(f"{p}/n", "integer") + ")}"
    return text


def _row(c: Cells, i: int) -> str:
    p = f"rows/{i}"
    r = c.get(p)
    sp = r["speedup"]
    speed = c.num(f"{p}/speedup", "decimal", places=1) if sp is None else c.num(
        f"{p}/speedup/value", "decimal", places=1, prefix=r"$\geq$\," if sp["censored"] else "") + r"$\times$"
    return row([c.lit(r["label"]), *(_time(c, f"{p}/{q}") for q in TIMES), speed,
                _gap(c, f"{p}/lp_gap_nocuts"), _gap(c, f"{p}/lp_gap_cuts")])


def _gap(c: Cells, p: str) -> str:
    """LP gap in edges: "0" when the bound is k_min, otherwise two decimals (1.00 does not round up)."""
    v = c.get(p)
    return c.num(p, "integer") if v == 0 else c.num(p, "decimal", places=2)


SPEEDUP_PROBLEMS = ("lex", "kmin", "knee")      # the configurations in the speed-up sum


def _censored(c: Cells) -> bool:
    """A run without the cuts of a problem in the speed-up sum reached the time limit (the "≥")."""
    return any(x["problem"] in SPEEDUP_PROBLEMS for x in c.get("censored_without_cuts") or [])


def render(c: Cells) -> str:
    header = [c.lit(r"& \multicolumn{5}{c}{Degree cuts, gap 0: time (ms)} & Cuts & "
                    r"\multicolumn{2}{c}{LP gap} \\"),
              c.lit(r"\cmidrule(lr){2-6} \cmidrule(lr){8-9}"),
              c.lit(r"Dataset & Lex & $\sum_e x_e$ & $k = k_{\min}$ & Two-stage & $k = k^*_3$ & "
                    r"speed-up & no cuts & cuts \\")]
    caption = (c.lit(r"Solve times of the exact models, in ms (median of ") + c.num("reps", "integer")
               + " runs; the largest standard deviation is " + c.num("cv_max", "percent", places=1)
               + c.lit(r" of its mean). Lex: lexicographic model~\eqref{eq:direct}; $\sum_e x_e$: fewest edges only; "
                       r"Two-stage: $\sum_e x_e$ followed by the fixed budget $k_{\min}$; $k = k_{\min}$, $k = k^*_3$: "
                       r"fixed-budget model at $k_{\min}$ and at the sparse knee")
               + ((c.lit(r"; ($n$ = \dots): number of runs, if fewer than ") + c.num("reps", "integer"))
                  if c.get("short") else "")
               + c.lit(r". Cuts speed-up: summed median time of Lex, $k = k_{\min}$ and $k = k^*_3$ without the degree "
                       r"cuts over that with them")
               + (c.lit(r" ($\geq$: a run without the cuts reached the time limit)") if _censored(c) else "")
               + c.lit(r". LP gap: $k_{\min} - z_{\text{LP}}$, in edges, with $z_{\text{LP}}$ the optimum of the LP "
                       r"relaxation of the minimum-size model; below 1, the bound rounds up to $k_{\min}$."))
    body = [_row(c, i) for i in range(len(c.get("rows")))]
    return table(FILE, LABEL, caption, "lrrrrrrrr", header, body, wide=True)
