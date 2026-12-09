"""s12_fig_inputs: the input files of the figures, from the current results only.

Format of :mod:`dfgx.figures.inputs` (one folder): ``datasets.csv`` (group, |V|, k_min, the
knees and the ends of the main and the wide window, W_full), ``models.csv`` (the five
heuristics and OPT_min, OPT_knee, OPT_knee4 with k, W, fitness, P_ent and, for the exact models,
the number of optima and the ranges over the optima evaluated), ``equal_budget.csv`` (the exact
model at each heuristic's budget) and ``pareto/<id>.csv`` (the certified front). The synthetic
examples of [1] have no logs: their rows give k and W only (no quality values, no equal-budget
rows); the fronts figure shows them only on request (``--with-examples``), the quality figures
never. The illustrative example (quick mode) is not in the figures. Exact values are those of the
canonical optimum; empty cells: not computed. The consistency checks of
:func:`dfgx.figures.inputs.check` run strictly (warnings are errors): gate 8 of verify.
"""
from __future__ import annotations

from ...figures.inputs import check, load
from ...report import loads
from ...report.datasets import DATASETS
from .common import by_id, read_csv, write_csv, write_json
from .s06_knee import knee_rows

NAME = "s12_fig_inputs"
DEPENDS = ("s02_facts", "s03_heuristics", "s04_kmin", "s06_knee", "s05_frontier", "s11_analysis")
CONFIG = ()
VERSION = 3
OPT = {"OM": "OPT_min", "OKnee3": "OPT_knee", "OKnee4": "OPT_knee4"}
HEUR = ("G", "TWE+G", "SMf+G", "TWE", "SMf")


def inputs(ctx):
    return []


def plain(label: str) -> str:
    return label.replace("\\ ", " ").replace("\\", "")


def _f(v):
    return "" if v is None else repr(float(v))


def run(ctx, out):
    facts = by_id(read_csv(ctx.stage_dir("s02_facts") / "facts.csv"))
    kmin = by_id(read_csv(ctx.stage_dir("s04_kmin") / "kmin.csv"))
    knee = {(r["dataset"], r["model"]): r for r in knee_rows(ctx)}
    heur = {(r["dataset"], r["family"]): r for r in read_csv(ctx.stage_dir("s03_heuristics") / "heuristics.csv")}
    s05 = read_csv(ctx.stage_dir("s05_frontier") / "knees.csv")
    knees = {r["dataset"]: r for r in s05 if r["window"] == "main"}
    knees4 = {r["dataset"]: r for r in s05 if r["window"] == "wide"}
    values = loads((ctx.stage_dir("s11_analysis") / "values.json").read_text(encoding="utf-8"))
    an = loads((ctx.stage_dir("s11_analysis") / "analysis.json").read_text(encoding="utf-8"))
    ds_rows, model_rows, eqb_rows = [], [], []
    for ds in ctx.cfg.datasets:
        if ds.group == "example" or (ds.group == "real" and ds.id not in values):
            continue
        f, km, kn, kn4 = facts[ds.id], kmin[ds.id], knees.get(ds.id, {}), knees4.get(ds.id, {})
        ds_rows.append({"dataset": ds.id, "label": plain(DATASETS[ds.id].label), "group": ds.group,
                        "n_vertices": int(f["n_vertices"]), "k_min": int(km["k"]),
                        "k_star": kn.get("k_star", ""), "k_max": kn.get("k_max", ""),
                        "k_star4": kn4.get("k_star", ""), "k_max4": kn4.get("k_max", ""), "W_full": int(f["w_full"])})
        if ds.group == "real":
            model_rows += quality_rows(ds.id, values[ds.id])
            for r in an["equal_budget"]["rows"]:
                if r["dataset"] != ds.id:
                    continue
                e = r["exact"]
                eqb_rows.append({"dataset": ds.id, "family": r["family"], "k": r["k"], "n_opt": e["n_optima"],
                                 "fit_opt": _f(e["fitness"]["value"]), "fit_opt_lo": _f(e["fitness"]["lo"]),
                                 "fit_opt_hi": _f(e["fitness"]["hi"]), "pent_opt": _f(e["p_ent"]["value"]),
                                 "pent_opt_lo": _f(e["p_ent"]["lo"]), "pent_opt_hi": _f(e["p_ent"]["hi"])})
        else:
            model_rows += [{"dataset": ds.id, "model": h, "k": int(heur[ds.id, h]["k"]), "W": int(heur[ds.id, h]["W"])}
                           for h in HEUR]
            exact = {"OM": km, **{n: knee[ds.id, n] for n in ("OKnee3", "OKnee4") if (ds.id, n) in knee}}
            model_rows += [{"dataset": ds.id, "model": OPT[n], "k": int(r["k"]), "W": int(r["w_star"]),
                            "n_opt": int(r["n_optima"])} for n, r in exact.items()]
        front = read_csv(ctx.stage_dir("s05_frontier") / "pareto" / f"{ds.id}.csv")
        write_csv(out / "pareto" / f"{ds.id}.csv", [{"k": r["k"], "W": r["W"]} for r in front], ["k", "W"])
    write_csv(out / "datasets.csv", ds_rows, ["dataset", "label", "group", "n_vertices", "k_min", "k_star", "k_max",
                                              "k_star4", "k_max4", "W_full"])
    write_csv(out / "models.csv", model_rows, ["dataset", "model", "k", "W", "fitness", "p_ent", "n_opt", "fitness_lo",
                                               "fitness_hi", "p_ent_lo", "p_ent_hi"])
    write_csv(out / "equal_budget.csv", eqb_rows, ["dataset", "family", "k", "n_opt", "fit_opt", "fit_opt_lo",
                                                   "fit_opt_hi", "pent_opt", "pent_opt_lo", "pent_opt_hi"])
    errors, warnings = check(load(out))
    write_json(out / "checks.json", {"errors": errors, "warnings": warnings})
    if errors or warnings:
        raise ValueError("figure inputs inconsistent (gate 8): " + "; ".join((errors + warnings)[:5]))
    return {"datasets": len(ds_rows), "models": len(model_rows), "equal_budget": len(eqb_rows)}


def quality_rows(dataset: str, v) -> list[dict]:
    """The heuristics and exact models of a real-life log with their quality values."""
    rows = []
    for name in (*HEUR, *(n for n in OPT if n in v)):
        s = v[name]
        row = {"dataset": dataset, "model": OPT.get(name, name), "k": s["k"], "W": s["W"],
               "fitness": _f(s["fitness"]["value"]), "p_ent": _f(s["p_ent"]["value"])}
        if name in OPT:
            row.update(n_opt=s["n_optima"], fitness_lo=_f(s["fitness"]["lo"]), fitness_hi=_f(s["fitness"]["hi"]),
                       p_ent_lo=_f(s["p_ent"]["lo"]), p_ent_hi=_f(s["p_ent"]["hi"]))
        rows.append(row)
    return rows
