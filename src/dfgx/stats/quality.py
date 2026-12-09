"""Comparisons of model quality beyond the two analyses of :mod:`.analysis`: equal budgets, the
decomposition, dominance.

Inputs are plain values per log (fitness as exact fractions, Entropia precision as floats;
``None`` = not computed); every count and median is exact.

* :func:`equal_budget_stats`: per heuristic family and metric, the exact model at the
  family's budget (canonical optimum) against the heuristic: wins / ties / losses of the
  canonical optimum, outcomes that depend on the optimum (the range over optima contains the
  heuristic's value), median and mean difference, and the exact Wilcoxon test with Holm over
  the families of a metric. A metric is tested only when the smallest attainable
  Holm-adjusted p could fall below α (m families: 2m / 2ⁿ < α); otherwise the rows are
  descriptive, as for Entropia precision on 7 logs.
* :func:`decomposition`: for a knee k* (k*_3 or k*_4), F(OPT(k*)) − F(H) = [F(OPT(k*)) − F(OPT(k_H))] + [F(OPT(k_H)) − F(H)],
  the budget shift (from the heuristic's size to the knee) plus the selection (choice of edges
  at the same size), summarised for the families with the greedy step (G, TWE+G, SMf+G),
  without it (TWE, SMf) and all five.
* :func:`dominance`: a heuristic model is dominated when an exact model (by default OM or OKnee3;
  the pipeline passes each set it reports) has no more edges, a higher fitness and, with ``precision``, at least the same precision.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

from .posthoc import holm, signed_rank
from .ranks import exact, median

FAMILIES = ("G", "TWE", "TWE+G", "SMf", "SMf+G")
GROUPS = {"greedy": ("G", "TWE+G", "SMf+G"), "plain": ("TWE", "SMf"), "all": FAMILIES}
EXACT_MODELS = ("OM", "OKnee3")


def outcome(exact_value, lo, hi, heuristic) -> str:
    """"win", "loss", "tie" or "depends" (on the optimum) of the exact model against the heuristic."""
    lo = exact_value if lo is None else lo
    hi = exact_value if hi is None else hi
    if exact(lo) > exact(heuristic):
        return "win"
    if exact(hi) < exact(heuristic):
        return "loss"
    if exact(lo) == exact(hi) == exact(heuristic):
        return "tie"
    return "depends"


def _alpha(alpha) -> Fraction:
    return Fraction(str(alpha)) if isinstance(alpha, float) else Fraction(alpha)


def holm_testable(n: int, m: int, alpha) -> bool:
    """True when an exact two-sided test on n pairs can survive Holm over m tests: 2m / 2ⁿ < α."""
    if n <= 0 or m <= 0:
        return False
    return Fraction(2 * m, 2 ** n) < _alpha(alpha)


def equal_budget_stats(rows: Sequence[Mapping], metrics: Sequence[str] = ("fitness", "p_ent"),
                       families: Sequence[str] = FAMILIES, alpha=Fraction(1, 20)) -> dict:
    """``rows``: one per (log, family) with ``family``, ``exact`` and ``heuristic`` dicts of
    metric -> value and ``exact_lo`` / ``exact_hi`` (ranges over optima). Returns
    metric -> {"families": {family: {...}}, "all": {...}}."""
    out = {}
    for metric in metrics:
        per = {}
        for fam in families:
            sub = [r for r in rows if r["family"] == fam and r["exact"].get(metric) is not None
                   and r["heuristic"].get(metric) is not None]
            xs = [exact(r["exact"][metric]) for r in sub]
            ys = [exact(r["heuristic"][metric]) for r in sub]
            d = [x - y for x, y in zip(xs, ys)]
            oc = [outcome(r["exact"][metric], r["exact_lo"].get(metric), r["exact_hi"].get(metric),
                          r["heuristic"][metric]) for r in sub]
            per[fam] = {"n": len(sub), "logs": [r["dataset"] for r in sub],
                        "wins": sum(v > 0 for v in d), "ties": sum(v == 0 for v in d), "losses": sum(v < 0 for v in d),
                        "depends_on_optimum": oc.count("depends"),
                        "median_difference": median(d) if d else None,
                        "mean_difference": sum(d, Fraction(0)) / len(d) if d else None,
                        "min_difference": min(d) if d else None, "max_difference": max(d) if d else None,
                        "p": signed_rank(xs, ys).p_value if d else None,
                        "rank_biserial": signed_rank(xs, ys).rank_biserial if d else None}
        m = sum(1 for v in per.values() if v["n"])
        for v in per.values():
            v["tested"] = holm_testable(v["n"], m, alpha)
        adj = holm({f: v["p"] for f, v in per.items() if v["tested"]}) if any(v["tested"] for v in per.values()) else {}
        for f, v in per.items():
            v["p_holm"] = adj.get(f)
            v["reject_holm"] = None if f not in adj else adj[f] <= _alpha(alpha)
            if not v["tested"]:
                v["p"] = None
        total = {q: sum(v[q] for v in per.values()) for q in ("n", "wins", "ties", "losses", "depends_on_optimum")}
        out[metric] = {"families": per, "all": total, "holm_m": sum(v["tested"] for v in per.values())}
    return out


def _summary(values: Sequence[Fraction]) -> dict:
    return {"n": len(values), "mean": sum(values, Fraction(0)) / len(values) if values else None,
            "median": median(values) if values else None}


def decomposition(rows: Sequence[Mapping], groups: Mapping[str, Sequence[str]] = GROUPS) -> dict:
    """``rows``: per (log, family) the fitness of the reference model OPT(k*) (``f_ref``), of
    OPT(k_H) (``f_opt``) and of H (``f_heur``). Components per row (``budget_shift``,
    ``selection``, ``total``) and their means and medians per group and per family."""
    comp = []
    for r in rows:
        if None in (r.get("f_ref"), r.get("f_opt"), r.get("f_heur")):
            continue
        fr, fo, fh = exact(r["f_ref"]), exact(r["f_opt"]), exact(r["f_heur"])
        comp.append({"dataset": r["dataset"], "family": r["family"], "budget_shift": fr - fo, "selection": fo - fh,
                     "total": fr - fh})
    parts = ("budget_shift", "selection", "total")
    out = {"rows": comp, "groups": {}, "families": {}}
    for g, fams in groups.items():
        sub = [c for c in comp if c["family"] in fams]
        out["groups"][g] = {"families": list(fams), **{q: _summary([c[q] for c in sub]) for q in parts}}
    for f in FAMILIES:
        sub = [c for c in comp if c["family"] == f]
        out["families"][f] = {q: _summary([c[q] for c in sub]) for q in parts}
    return out


def paired_gain(x: Mapping[str, object], y: Mapping[str, object]) -> dict:
    """x − y over the logs where both are known: median, wins / ties / losses, exact two-sided p."""
    logs = sorted(g for g in x if x[g] is not None and y.get(g) is not None)
    xs, ys = [exact(x[g]) for g in logs], [exact(y[g]) for g in logs]
    d = [a - b for a, b in zip(xs, ys)]
    if not d:
        return {"n": 0}
    w = signed_rank(xs, ys)
    return {"n": len(d), "logs": logs, "median": median(d), "mean": sum(d, Fraction(0)) / len(d),
            "wins": sum(v > 0 for v in d), "ties": sum(v == 0 for v in d), "losses": sum(v < 0 for v in d),
            "p": w.p_value, "rank_biserial": w.rank_biserial}


def dominance(models: Mapping[str, Mapping[str, Mapping]], families: Sequence[str] = FAMILIES,
              exact_models: Sequence[str] = EXACT_MODELS, precision: bool = True) -> dict:
    """``models[log][name]`` = {"k", "fitness", "p_ent"}. A heuristic is dominated when an exact
    model has k ≤ k_H, a higher fitness and, with ``precision``, at least the same precision.
    Logs where any heuristic lacks a value are left out (listed)."""
    metrics = ("fitness", "p_ent") if precision else ("fitness",)
    cases, left_out = [], []
    for log in sorted(models):
        row = models[log]
        heur = [row.get(f) for f in families]
        if any(h is None or any(h.get(m) is None for m in metrics) for h in heur):
            left_out.append(log)
            continue
        for fam in families:
            h = row[fam]
            by = [x for x in exact_models if row.get(x) and all(row[x].get(m) is not None for m in metrics)
                  and row[x]["k"] <= h["k"] and exact(row[x]["fitness"]) > exact(h["fitness"])
                  and (not precision or exact(row[x]["p_ent"]) >= exact(h["p_ent"]))]
            cases.append({"dataset": log, "family": fam, "dominated": bool(by), "by": by})
    n_dom = sum(c["dominated"] for c in cases)
    return {"precision": precision, "exact_models": list(exact_models), "cases": cases, "n": len(cases),
            "dominated": n_dom,
            "share": Fraction(n_dom, len(cases)) if cases else None,
            "logs": sorted({c["dataset"] for c in cases}), "left_out": left_out,
            "by_family": {f: sum(c["dominated"] for c in cases if c["family"] == f) for f in families}}
