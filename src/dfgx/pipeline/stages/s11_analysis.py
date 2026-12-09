"""s11_analysis: values per model, the comparisons with the heuristics, equal budgets, decomposition,
dominance.

From the fitness (s08_fitness) and precision (s09_entropia) of every distinct model:

* per log and slot (heuristic, OM, OKnee3, OKnee4, exact model at a heuristic's budget) the value of
  the reported model (the canonical optimum) and the range over the optima evaluated; F1 =
  harmonic mean of fitness and P_ent per model;
* the two knee models OKnee3 (main window) and OKnee4 (wide window) against G, TWE, TWE+G, SMf,
  SMf+G: fitness with exact Wilcoxon tests, Holm over the five of each knee model and over all ten
  (:func:`dfgx.stats.knee_comparisons`), precision described only, and the descriptive statistics per model over
  the logs;
* equal budgets: the exact model at each heuristic's budget against the heuristic
  (:func:`dfgx.stats.equal_budget_stats`) and the relative weight gap (W* − W_H) / W*;
* the decomposition F(OKnee3) − F(H) into the budget shift and the selection (also for OKnee4), the
  gains OKnee3 − OM and OKnee4 − OM, and dominance of the heuristics by OM, by each knee model and by
  OM or a knee model, on size and fitness (all logs) and on size, fitness and precision (the logs
  with precision);
* robustness checks with the same fitness comparisons (knee model, equal budgets, dominance):
  the other measure of fitness (``alternative_fitness``) and the other setting of
  ``evaluation.self_loops`` (``alternative_self_loops``, fitness and precision).

Fitness (``[analysis] fitness``): ``trace``, the mean fitness of the traces, as reported in [1]
(default), or ``log``, 1 − Σ n·cost / Σ n·bwc over the log.

The statistics use the real-life logs only; ``values.json`` also has the illustrative example
(quick mode). Writes ``values.json`` (and ``values_alt.json``, the other self-loop setting) and
``analysis.json`` (exact fractions as ``{"fraction": "a/b"}``), the inputs of the tables, the
macros and the figure inputs.
"""
from __future__ import annotations

from fractions import Fraction

from ...report.cells import dumps
from ...report.tables.common import describe
from ...stats import knee_comparisons, decomposition, dominance, equal_budget_stats, paired_gain
from ...stats.analysis import HEURISTICS
from .common import FAMILIES, read_csv, read_json
from .s06_knee import MODEL as KNEE
from .s06_knee import MODEL4 as KNEE4
from .slots import read_slots, self_loop_policies

NAME = "s11_analysis"
DEPENDS = ("s03_heuristics", "s07_equal_budget", "s08_fitness", "s09_entropia")
CONFIG = ("analysis", "evaluation")
VERSION = 1
METRICS = ("fitness", "p_ent", "f1")
CONTROLS = (KNEE, KNEE4)
COMPARED_MODELS = (*CONTROLS, *HEURISTICS)
EXACT = ("OM", KNEE, KNEE4)
# dominance by: OM or OKnee3 ("either"), OM or OKnee4 ("either4"), each model alone, any of the three
DOMINANCE = {"either": ("OM", KNEE), "either4": ("OM", KNEE4), "OM": ("OM",), KNEE: (KNEE,), KNEE4: (KNEE4,),
             "any": EXACT}
FILES = {False: ("fitness.csv", "precision.csv"), True: ("fitness_alt.csv", "precision_alt.csv")}


def inputs(ctx):
    return []


FITNESS_MEASURES = ("trace", "log")


def fitness_value(r: dict, measure: str) -> Fraction:
    """Exact fitness of a row of ``fitness.csv``: ``trace`` = mean fitness of the traces (as reported
    in [1]), ``log`` = 1 − Σ n·cost / Σ n·bwc over the whole log."""
    if measure == "trace":
        return Fraction(int(r["trace_fitness_num"]), int(r["trace_fitness_den"]))
    if measure == "log":
        return 1 - Fraction(int(r["cost"]), int(r["bwc"]))
    raise ValueError(f"unknown fitness measure {measure!r}")


def metric_values(ctx, measure: str = "trace", alt_loops: bool = False) -> tuple[dict, dict, dict]:
    """(fitness, precision, statuses) per (dataset, model hash); fitness exact, by ``measure``;
    ``alt_loops``: the other setting of ``evaluation.self_loops``."""
    fit, prec, status = {}, {}, {}
    f_name, p_name = FILES[alt_loops]
    for r in read_csv(ctx.stage_dir("s08_fitness") / f_name):
        key = (r["dataset"], r["model_hash"])
        status[key] = {"fitness": r["status"]}
        if r["status"] == "ok":
            fit[key] = fitness_value(r, measure)
    for r in read_csv(ctx.stage_dir("s09_entropia") / p_name):
        key = (r["dataset"], r["model_hash"])
        status.setdefault(key, {})["p_ent"] = r["status"]
        if r["status"] == "ok":
            prec[key] = float(r["precision"])
        elif r["status"] == "empty_intersection":
            prec[key] = 0.0
    return fit, prec, status


def f1(f, p):
    if f is None or p is None:
        return None
    f = float(f)
    return 0.0 if f + p == 0 else 2 * f * p / (f + p)


def _range(values: list) -> dict:
    vals = [v for v in values if v is not None]
    return {"value": values[0] if values else None, "lo": min(vals) if vals else None,
            "hi": max(vals) if vals else None, "n": len(vals), "n_models": len(values)}


def slot_values(ctx, measure: str = "trace", alt_loops: bool = False) -> dict:
    fit, prec, status = metric_values(ctx, measure, alt_loops)
    out: dict = {}
    for s in read_slots(ctx.stage_dir("s08_fitness")):
        ds = s["dataset"]
        per = {"fitness": [fit.get((ds, h)) for h in s["models"]], "p_ent": [prec.get((ds, h)) for h in s["models"]]}
        per["f1"] = [f1(a, b) for a, b in zip(per["fitness"], per["p_ent"])]
        out.setdefault(ds, {})[s["slot"]] = {
            "kind": s["kind"], "k": int(s["k"]), "W": int(s["W"]), "model_hash": s["models"][0],
            "n_optima": int(s["n_optima"]) if s["n_optima"] else None,
            "optima_complete": (s["optima_complete"] == "True") if s["optima_complete"] else None,
            "models": s["models"], "status": [status.get((ds, h), {}) for h in s["models"]],
            **{m: _range(per[m]) for m in METRICS}}
    return out


def real_only(ctx, values: dict) -> dict:
    """The values of the real-life logs: the statistics leave out the illustrative example."""
    real = {d.id for d in ctx.cfg.real()}
    return {ds: v for ds, v in values.items() if ds in real}


def comparison_panel(values: dict, metric: str, tests: str, a: dict) -> tuple[dict, dict, dict]:
    table = {ds: {m: v[m][metric]["value"] for m in (*COMPARED_MODELS, "OM") if m in v} for ds, v in values.items()}
    controls = tuple(c for c in CONTROLS if any(table[g].get(c) is not None for g in table))
    res = knee_comparisons(table, metric, controls=controls, tests=tests, alpha=float(a.get("alpha", 0.05)),
             n_boot=int(a.get("n_boot", 10000)), seed=int(a.get("seed", 42)), level=float(a.get("level", 0.95)))
    logs = sorted(set().union(*(set(x["logs"]) for x in res["analyses"].values())))
    desc, extremes = {}, {}
    for m in (*COMPARED_MODELS, "OM"):
        vals = [table[g][m] for g in logs if table[g].get(m) is not None]
        desc[m] = describe(vals) if len(vals) > 1 else None
        extremes[m] = (min(vals), max(vals)) if vals else (None, None)
    return res, desc, extremes


def dominance_all(values: dict) -> dict:
    """Dominance by OM, by each knee model and by OM or a knee model (``DOMINANCE``): on size and
    fitness (all logs) and on size, fitness and precision (the logs with precision)."""
    models = {ds: {m: {"k": v[m]["k"], "fitness": v[m]["fitness"]["value"], "p_ent": v[m]["p_ent"]["value"]}
                   for m in (*FAMILIES, *EXACT) if m in v} for ds, v in values.items()}
    return {what: {by: dominance(models, exact_models=ms, precision=what == "precision")
                   for by, ms in DOMINANCE.items()} for what in ("fitness", "precision")}


def equal_budget_rows(ctx, values: dict) -> list[dict]:
    heur = {(r["dataset"], r["family"]): r for r in read_csv(ctx.stage_dir("s03_heuristics") / "heuristics.csv")}
    rows = []
    for r in read_csv(ctx.stage_dir("s07_equal_budget") / "equal_budget.csv"):
        ds, fam, k = r["dataset"], r["family"], int(r["k"])
        if ds not in values:
            continue
        h, e = values[ds][fam], values[ds][f"k{k}"]
        rows.append({"dataset": ds, "family": fam, "k": k,
                     "heuristic": {"model_hash": heur[ds, fam]["model_hash"], "W": int(r["w_heur"]),
                                   **{m: h[m]["value"] for m in METRICS}},
                     "exact": {"model_hash": e["model_hash"], "W": int(r["w_star"]), "n_optima": e["n_optima"],
                               "optima_complete": e["optima_complete"],
                               **{m: {q: e[m][q] for q in ("value", "lo", "hi")} for m in METRICS}},
                     "exact_lo": {m: e[m]["lo"] for m in METRICS}, "exact_hi": {m: e[m]["hi"] for m in METRICS},
                     "rel_gap_w": Fraction(int(r["w_star"]) - int(r["w_heur"]), int(r["w_star"]))})
    return rows


def fitness_comparisons(ctx, values: dict, a: dict, metrics=("fitness",)) -> dict:
    """The comparisons of :func:`run` for ``metrics`` (the robustness checks): the knee model
    against the heuristics, equal budgets, decomposition and dominance."""
    out = {}
    for metric in metrics:
        out.setdefault("knee_comparisons", {})[metric] = comparison_panel(values, metric, "all" if metric == "fitness" else "none", a)[0]
    eqb = equal_budget_rows(ctx, values)
    flat = [dict(r, exact={m: r["exact"][m]["value"] for m in METRICS}) for r in eqb]
    out["equal_budget_stats"] = equal_budget_stats(flat, metrics, alpha=Fraction(str(a.get("alpha", 0.05))))
    out["decomposition"] = decomposition_rows(values, eqb)
    out["dominance"] = dominance_all(values)
    return out


def decomposition_rows(values: dict, eqb: list[dict], ref: str = KNEE) -> dict:
    return decomposition([{"dataset": r["dataset"], "family": r["family"],
                           "f_ref": values[r["dataset"]].get(ref, {}).get("fitness", {}).get("value"),
                           "f_opt": r["exact"]["fitness"]["value"], "f_heur": r["heuristic"]["fitness"]}
                          for r in eqb])


def run(ctx, out):
    a = ctx.cfg.section("analysis")
    measure = str(a.get("fitness", "trace"))
    if measure not in FITNESS_MEASURES:
        raise ValueError(f"[analysis] fitness = {measure!r}: one of {FITNESS_MEASURES}")
    other = next(m for m in FITNESS_MEASURES if m != measure)
    loops, other_loops = self_loop_policies(ctx)
    every = slot_values(ctx, measure)
    values = real_only(ctx, every)
    fit_cmp, fit_desc, fit_ext = comparison_panel(values, "fitness", "all", a)
    prec_cmp, prec_desc, prec_ext = comparison_panel(values, "p_ent", "none", a)
    eqb = equal_budget_rows(ctx, values)
    flat = [dict(r, exact={m: r["exact"][m]["value"] for m in METRICS}) for r in eqb]
    eqb_stats = equal_budget_stats(flat, ("fitness", "p_ent"), alpha=Fraction(str(a.get("alpha", 0.05))))
    gaps = {}
    for fam in FAMILIES:
        g = sorted(r["rel_gap_w"] for r in eqb if r["family"] == fam)
        gaps[fam] = (g[(len(g) - 1) // 2] + g[len(g) // 2]) / 2 if g else None
    dec = {k: decomposition_rows(values, eqb, k) for k in CONTROLS}
    gain = {k: paired_gain({ds: v[k]["fitness"]["value"] for ds, v in values.items() if k in v},
                           {ds: v["OM"]["fitness"]["value"] for ds, v in values.items()}) for k in CONTROLS}
    every_alt = slot_values(ctx, measure, alt_loops=True)
    setup = read_json(ctx.stage_dir("s09_entropia") / "setup.json")
    analysis = {"fitness_measure": measure, "self_loops": loops,
                "knee_comparisons": {"fitness": fit_cmp, "p_ent": prec_cmp},
                "describe": {"fitness": fit_desc, "p_ent": prec_desc},
                "extremes": {"fitness": fit_ext, "p_ent": prec_ext},
                "equal_budget": {"rows": eqb, "stats": eqb_stats, "weight_gap_median": gaps},
                "decomposition": dec[KNEE], "decomposition4": dec[KNEE4], "kmin_to_knee": gain[KNEE],
                "kmin_to_knee4": gain[KNEE4], "dominance": dominance_all(values),
                "alternative_fitness": dict(fitness_comparisons(ctx, real_only(ctx, slot_values(ctx, other)), a),
                                            measure=other),
                "alternative_self_loops": dict(fitness_comparisons(ctx, real_only(ctx, every_alt), a,
                                                                   ("fitness", "p_ent")), self_loops=other_loops),
                "entropia": {k: setup.get(k) for k in ("enabled", "available", "reason", "skips", "maxn", "timeout",
                                                     "datasets")}}
    (out / "values.json").write_text(dumps(every), encoding="utf-8")
    (out / "values_alt.json").write_text(dumps(every_alt), encoding="utf-8")
    (out / "analysis.json").write_text(dumps(analysis), encoding="utf-8")
    f = fit_cmp["analyses"]
    return {"logs": len(values), "fitness": measure, "self_loops": loops,
            "fitness_logs": {c: len(f[c]["logs"]) for c in f},
            "precision_logs": {c: len(prec_cmp["analyses"][c]["logs"]) for c in prec_cmp["analyses"]},
            "equal_budget_rows": len(eqb),
            "dominated": {w: f"{d['either']['dominated']}/{d['either']['n']}" for w, d in analysis["dominance"].items()}}
