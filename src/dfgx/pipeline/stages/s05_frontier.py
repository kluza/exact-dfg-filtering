"""s05: the certified front W*(k) of every dataset and its knees.

The front runs from k_min to the largest of the ends of the two knee windows and the largest
heuristic model (:func:`dfgx.frontier.k_front`), with the point cache in
``<results>/cache/fronts`` (validated header, resumable). The first point must equal the
result of s04 (gate 5). ``knees.csv`` has the knee of the main and of the wide window (Kneedle on
the whole window) and, as a check of the shortcut, the knee found by bisection
(:func:`dfgx.frontier.knee_bisection`) with the number of budgets it needs.
"""
from __future__ import annotations

from ...exact import ExactModel
from ...frontier import WINDOWS, FrontInfo, compute_front, knee, knee_bisection, window_end
from ...frontier import k_front
from .common import by_id, configure, read_csv, read_full, write_csv

NAME = "s05_frontier"
DEPENDS = ("s02_facts", "s03_heuristics", "s04_kmin")
CONFIG = ("solver",)
VERSION = 1


def inputs(ctx):
    return [ctx.cfg.path(ds.dfg) for ds in ctx.cfg.datasets]


def h_max(ctx) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in read_csv(ctx.stage_dir("s03_heuristics") / "heuristics.csv"):
        out[r["dataset"]] = max(out.get(r["dataset"], 0), int(r["k"]))
    return out


def front_infos(ctx, datasets=None) -> list[FrontInfo]:
    """FrontInfo of the datasets from the outputs of s02, s03 and s05."""
    facts = by_id(read_csv(ctx.stage_dir("s02_facts") / "facts.csv"))
    out = []
    for ds in datasets or ctx.cfg.datasets:
        rows = read_csv(ctx.stage_dir("s05_frontier") / "pareto" / f"{ds.id}.csv")
        f = facts[ds.id]
        out.append(FrontInfo(ds.id, int(f["n_vertices"]), int(f["n_edges"]), int(f["w_full"]),
                             tuple(int(r["k"]) for r in rows), tuple(int(r["W"]) for r in rows)))
    return out


def run(ctx, out):
    configure(ctx)
    facts = by_id(read_csv(ctx.stage_dir("s02_facts") / "facts.csv"))
    kmin = by_id(read_csv(ctx.stage_dir("s04_kmin") / "kmin.csv"))
    hm = h_max(ctx)
    knees, total = [], 0
    for ds in ctx.cfg.datasets:
        V, E, km = int(facts[ds.id]["n_vertices"]), int(facts[ds.id]["n_edges"]), int(kmin[ds.id]["k"])
        k_to = k_front(V, km, E, hm[ds.id])
        model = ExactModel(read_full(ctx, ds).without_self_loops())
        front = compute_front(model, k_to, cache=ctx.cache("fronts") / f"{ds.id}.jsonl")
        if (front.k_min, front.Ws[0]) != (km, int(kmin[ds.id]["w_star"])):
            raise ValueError(f"{ds.id}: front starts at ({front.k_min}, {front.Ws[0]}), s04 gave "
                             f"({km}, {kmin[ds.id]['w_star']})")
        write_csv(out / "pareto" / f"{ds.id}.csv",
                  [{"k": p.k, "W": p.W, "certified": p.certified, "dual_bound": p.dual_bound, "source": p.source,
                    "time_run": round(p.time_run, 4)} for p in front.points],
                  ["k", "W", "certified", "dual_bound", "source", "time_run"])
        info = FrontInfo(ds.id, V, E, int(facts[ds.id]["w_full"]), front.ks, front.Ws)
        w_of = dict(zip(front.ks, front.Ws))
        for w in WINDOWS:
            end = window_end(info, w)
            kb, used = knee_bisection(w_of.__getitem__, km, end)
            knees.append({"dataset": ds.id, "window": w, "k_max": end, "k_star": knee(info, w), "k_bisection": kb,
                          "budgets": end - km + 1, "bisection_budgets": len(used)})
        total += len(front.points)
        ctx.report(f"  {ds.id}: front {front.k_min}..{front.k_to}, knees {knees[-2]['k_star']} and {knees[-1]['k_star']}")
    write_csv(out / "knees.csv", knees, ["dataset", "window", "k_max", "k_star", "k_bisection", "budgets",
                                         "bisection_budgets"])
    return {"points": total}
