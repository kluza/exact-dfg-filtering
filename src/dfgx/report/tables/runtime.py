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
of the minimum-size model, (k_min − LP bound) / k_min, without and with the degree cuts.

The caption explains "(n = …)" only when a cell has fewer timed runs, and names the
configurations without the cuts that reached the time limit (the "≥" of the speed-up).

Input of :func:`data`: the rows of ``summary.csv`` of s13 (with numbers), its ``speedup`` and
``settings``, and per log k_min and the two LP bounds (s04).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..cells import Cells
from ..datasets import DATASETS, ordered
from ..latex import row, table
from .common import lp_gap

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
                     "lp_gap_nocuts": None if k is None else lp_gap(k, km.get("lp_bound_nocuts")),
                     "lp_gap_cuts": None if k is None else lp_gap(k, km.get("lp_bound_cuts"))})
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
                c.num(f"{p}/lp_gap_nocuts", "percent", places=0), c.num(f"{p}/lp_gap_cuts", "percent", places=0)])


SPEEDUP_PROBLEMS = ("lex", "kmin", "knee")      # the configurations in the speed-up sum
PROBLEM_TEXT = {"lex": "the lexicographic model", "minsize": r"the first stage ($\Sigma x$)",
                "kmin": r"the fixed budget $k_{\min}$", "knee": r"the fixed budget $k^*_3$"}


def _censored_text(c: Cells) -> str:
    """What "≥" in the speed-up column means: the configurations without the cuts that reached
    the time limit, by name (empty when there are none)."""
    cases = [x for x in c.get("censored_without_cuts") or [] if x["problem"] in SPEEDUP_PROBLEMS]
    if not cases:
        return ""
    by_label: dict[str, list[str]] = {}
    for x in cases:
        by_label.setdefault(x["label"], []).append(PROBLEM_TEXT[x["problem"]])
    parts = [c.lit(" and ".join(problems) + " on " + label) for label, problems in by_label.items()]
    which = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    limit = "" if c.get("time_limit") is None else " of " + c.num("time_limit", "integer") + r"\,s"
    return r" ($\geq$: without the cuts, " + which + " reached the time limit" + limit + ")"


def render(c: Cells) -> str:
    header = [c.lit(r"& \multicolumn{5}{c}{\textbf{Degree cuts, gap 0}: time (ms)} & \textbf{Cuts} & "
                    r"\multicolumn{2}{c}{\textbf{LP gap}} \\"),
              c.lit(r"\cmidrule(lr){2-6} \cmidrule(lr){8-9}"),
              c.lit(r"\textbf{Dataset} & $\Lambda$ & $\Sigma x$ & $k = k_{\min}$ & \textbf{Two-stage} & $k = k^*_3$ & "
                    r"\textbf{speed-up} & \textbf{no cuts} & \textbf{cuts} \\")]
    caption = (c.lit(r"Solve times of the exact model (HiGHS ") + c.lit(c.get("highs")) + ", threads = "
               + c.num("threads", "integer") + c.lit(r"; time of \texttt{Highs.run()}): median of ")
               + c.num("reps", "integer") + " timed runs (after " + c.num("warmup", "integer")
               + " warm-up), in ms; the largest standard deviation is "
               + c.num("cv_max", "percent", places=1) + c.lit(
                   r" of its mean. $\Lambda$: lexicographic model, which finds $k_{\min}$ and $W^*(k_{\min})$ in one "
                   r"solve; $\Sigma x$: fewest edges only; \textbf{Two-stage}: $\Sigma x$ followed by the fixed budget "
                   r"$k_{\min}$; $k = k_{\min}$, $k = k^*_3$: fixed-budget model at the minimum size and at the sparse knee")
               + (c.lit(r"; ($n$ = \dots): fewer timed runs within the time budget of a configuration")
                  if c.get("short") else "")
               + c.lit(r". \textbf{Cuts speed-up}: sum of the median times of $\Lambda$, $k_{\min}$ and $k^*_3$ "
                       r"(equal budgets once) without the degree cuts over the sum with them") + _censored_text(c)
               + c.lit(r". \textbf{LP gap}: $(k_{\min} - z_{\text{LP}})/k_{\min}$, with $z_{\text{LP}}$ the optimum "
                       r"of the LP relaxation of the minimum-size model, without and with the degree cuts."))
    body = [_row(c, i) for i in range(len(c.get("rows")))]
    return table(FILE, LABEL, caption, "lrrrrrrrr", header, body, wide=True)
