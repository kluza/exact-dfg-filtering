"""s14: the tables, figures and text numbers (``numbers.tex``) of the article, each table and
``numbers.tex`` written with its data for the round-trip check (``dfgx.report``).

Tables: the minimum (s02, s03, s04), the solve times and LP bounds (s13, s04), the equal-size
comparison and the comparison of the two knee DFGs with the heuristics (s11), and the fronts with
both knees, the frontier time and the bisection (s05). ``numbers.tex``: the macros listed in
``config/article_macros.txt``, from the fronts, the non-nested optima (s10), the solve times and
the quality analyses (s11); a listed macro that could not be computed is left out, and verify
reports it (gate 7). Figures (``figures/``: equal sizes, decomposition, box plots of the knee
comparison, fronts) from the figure inputs of s12.
"""
from __future__ import annotations

from ...report import loads, macros, write
from ...report.tables import comparison, equal_size, optima, pareto, runtime
from .common import by_id, read_csv, read_json
from .s05_frontier import front_infos

NAME = "s14_tables_figures"
DEPENDS = ("s02_facts", "s03_heuristics", "s04_kmin", "s06_knee", "s05_frontier", "s10_nesting", "s08_fitness",
           "s11_analysis", "s12_fig_inputs", "s13_runtime")
CODE_EXTRA = ("figures",)      # the figure modules are loaded by name (dfgx.figures.figure)
CONFIG = ()
VERSION = 2
GENERATORS = (optima, runtime, equal_size, comparison, pareto, macros)
FIGURES = ("equal_budget", "decomposition", "knee_box", "pareto_grid")
QUALITY_FIGURES = ("equal_budget", "decomposition", "knee_box")
FACTS = ("n_vertices", "n_edges", "w_full")
ARTICLE_MACROS = "config/article_macros.txt"


def inputs(ctx):
    return [ctx.cfg.path(ARTICLE_MACROS)]


def article_macros(ctx) -> list[str]:
    """The names in ``config/article_macros.txt`` (one per line; ``#`` starts a comment)."""
    text = ctx.cfg.path(ARTICLE_MACROS).read_text(encoding="utf-8")
    names = [ln.split("#", 1)[0].strip() for ln in text.splitlines()]
    return [n for n in names if n]


def build(ctx) -> dict:
    """The data of every generator (tables and ``numbers.tex``), computed from the results of the
    stages before; ``verify`` computes it again and compares it with the stored data (gate 7)."""
    facts = {r["dataset"]: {k: int(r[k]) for k in FACTS} for r in read_csv(ctx.stage_dir("s02_facts") / "facts.csv")}
    heur: dict[str, dict[str, int]] = {}
    for r in read_csv(ctx.stage_dir("s03_heuristics") / "heuristics.csv"):
        heur.setdefault(r["dataset"], {})[r["family"]] = int(r["k"])
    kmin = {d: {"k_min": r["k"], "w_star": r["w_star"], "n_optima": r["n_optima"],
                "optima_complete": r["optima_complete"], "lp_bound_cuts": r.get("lp_bound_cuts"),
                "lp_bound_nocuts": r.get("lp_bound_nocuts")}
            for d, r in by_id(read_csv(ctx.stage_dir("s04_kmin") / "kmin.csv")).items()}
    fronts = front_infos(ctx)
    real = [f for f, ds in zip(fronts, ctx.cfg.datasets) if ds.group == "real"]
    times = {ds.id: {int(r["k"]): float(r["time_run"]) for r in
                     read_csv(ctx.stage_dir("s05_frontier") / "pareto" / f"{ds.id}.csv") if r.get("time_run")}
             for ds in ctx.cfg.datasets}
    s11 = ctx.stage_dir("s11_analysis")
    values = loads((s11 / "values.json").read_text(encoding="utf-8"))
    values_alt = loads((s11 / "values_alt.json").read_text(encoding="utf-8"))
    an = loads((s11 / "analysis.json").read_text(encoding="utf-8"))
    s13 = ctx.stage_dir("s13_runtime")
    times_rows = read_csv(s13 / "summary.csv")
    rt = read_json(s13 / "summary.json")
    real_ids = [d.id for d in ctx.cfg.real()]
    real_values = {g: v for g, v in values.items() if g in set(real_ids)}
    # the tables of the article show the real-life logs; the synthetic examples of [1] only when no
    # real-life log is in the run (they stay in the pipeline and its checks)
    shown = set(real_ids) or {ds.id for ds in ctx.cfg.datasets}
    data = {optima: optima.data(facts, heur, {d: r for d, r in kmin.items() if d in shown}),
            runtime: runtime.data(times_rows, rt["speedup"], rt["settings"], kmin),
            equal_size: equal_size.data(an["equal_budget"]["stats"], an["equal_budget"]["weight_gap_median"]),
            comparison: comparison.data(an["knee_comparisons"]["fitness"], an["knee_comparisons"]["p_ent"], real_values),
            pareto: pareto.data([f for f in fronts if f.name in shown], times)}
    nest = read_csv(ctx.stage_dir("s10_nesting") / "summary.csv")
    sets = [macros.fronts(data[pareto]), macros.frontier_time(data[pareto]),
            macros.comparisons(an["knee_comparisons"]["fitness"], "Fit"), macros.comparisons(an["knee_comparisons"]["p_ent"], "Prec"),
            *(macros.descriptive(m, an["describe"][m], an["extremes"][m]) for m in ("fitness", "p_ent")),
            macros.equal_budget(an["equal_budget"]["stats"], an["equal_budget"]["weight_gap_median"]),
            macros.decomposition(an["decomposition"], an["kmin_to_knee"]),
            macros.decomposition(an["decomposition4"], an["kmin_to_knee4"], "DecompFour"),
            macros.dominance(an["dominance"]), macros.knee_four(data[pareto], heur),
            macros.runtime(times_rows, rt["speedup"], rt["settings"], real_ids), macros.lp_bounds(kmin, real_ids),
            macros.structure(data[pareto], real, heur, kmin, an["equal_budget"]["rows"]),
            macros.box_pairs(values, {d: f["w_full"] for d, f in facts.items()}, real_ids),
            macros.exact_models(values, real_ids), macros.nesting([r for r in nest if r["dataset"] in set(real_ids)]),
            macros.alternative_fitness(an["alternative_fitness"]),
            macros.alternative_self_loops(an["alternative_self_loops"]),
            macros.self_loop_effect(values, values_alt, real_ids, an["self_loops"]),
            macros.repeated_activities(read_csv(ctx.stage_dir("s08_fitness") / "logs.csv"), real_ids)]
    data[macros] = macros.select(macros.data(*sets), article_macros(ctx))
    return data


def run(ctx, out):
    data = build(ctx)
    missing = [n for n in article_macros(ctx) if n not in data[macros]["macros"]]    # verify judges them
    for gen, d in data.items():
        write(gen, d, out)
    if missing:
        ctx.report(f"  numbers.tex: {len(missing)} macros of the article not computed in this mode")
    figs = figures(ctx, out / "figures")
    return {"files": sorted(p.name for p in out.iterdir()), "figures": figs, "macros_missing": missing}


def figures(ctx, folder) -> list[str]:
    """The figures from the figure inputs (strict checks: warnings stop them too). Without any
    evaluated event log the figures of fitness and precision are left out, and the fronts are
    drawn for the synthetic examples (the figure inputs list the logs that have quality values)."""
    from ...figures import figure

    data_dir = ctx.stage_dir("s12_fig_inputs")
    logs = [r for r in read_csv(data_dir / "datasets.csv") if r["group"] == "real"]
    names = FIGURES if logs else tuple(n for n in FIGURES if n not in QUALITY_FIGURES)
    notes = [] if logs else ["no event log evaluated: the figures of fitness and precision are left out, "
                             "the fronts are drawn for the synthetic examples"]
    for name in names:
        extra = {} if logs else {"with_examples": True}
        figure(name).make(data_dir, folder / f"fig_{name}", strict=True, report=notes.append, **extra)
    for n in notes:
        ctx.report(f"  figures: {n}")
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []
