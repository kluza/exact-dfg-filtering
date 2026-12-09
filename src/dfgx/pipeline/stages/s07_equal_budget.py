"""s07: the exact model at the budget of every heuristic (the equal-budget comparison).

One reported model (the canonical optimum) per distinct budget k_H of a dataset; budgets
equal to k_min or k* reuse s04 and s06. Checks: W*(k_H) ≥ W(H) and W*(k_H) = the front
of s05 (which reaches the largest heuristic). Rows per (dataset, family) with the weight gap.
"""
from __future__ import annotations

import shutil
from fractions import Fraction

from ...exact import ExactModel
from .common import (
    by_id,
    configure,
    read_csv,
    read_full,
    reported_row,
    save_model,
    save_optima,
    write_csv,
)
from .s06_knee import MODELS as KNEE_MODELS
from .s06_knee import front_w

NAME = "s07_equal_budget"
DEPENDS = ("s02_facts", "s03_heuristics", "s04_kmin", "s06_knee", "s05_frontier")
CONFIG = ("solver", "optima")
VERSION = 1
COLUMNS = ["dataset", "family", "k", "w_heur", "w_star", "gap_w", "rel_gap", "n_optima", "optima_complete", "route",
           "unique", "model_hash", "source"]


def inputs(ctx):
    return [ctx.cfg.path(ds.dfg) for ds in ctx.cfg.datasets]


def run(ctx, out):
    configure(ctx)
    heur = read_csv(ctx.stage_dir("s03_heuristics") / "heuristics.csv")
    kmin = by_id(read_csv(ctx.stage_dir("s04_kmin") / "kmin.csv"))
    knee = read_csv(ctx.stage_dir("s06_knee") / "knee.csv")
    o = ctx.cfg.section("optima")
    rows = []
    for ds in ctx.cfg.datasets:
        known = {int(kmin[ds.id]["k"]): ("s04_kmin", "OM", "kmin", kmin[ds.id])}
        for r in knee:
            if r["dataset"] == ds.id:
                known.setdefault(int(r["k"]), ("s06_knee", r["model"], KNEE_MODELS[r["model"]][1], r))
        W = front_w(ctx, ds.id)
        model, done = None, {}
        for h in (r for r in heur if r["dataset"] == ds.id):
            k = int(h["k"])
            if k not in done:
                dst = out / "models" / ds.id / f"k{k}.tgf"
                if k in known:
                    stage, name, folder, src = known[k]
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(ctx.stage_dir(stage) / "models" / ds.id / f"{name}.tgf", dst)
                    if (ctx.stage_dir(stage) / "optima" / ds.id / folder).exists():
                        shutil.copytree(ctx.stage_dir(stage) / "optima" / ds.id / folder, out / "optima" / ds.id / f"k{k}")
                    done[k] = dict({c: src.get(c) for c in ("k", "w_star", "n_optima", "optima_complete", "route",
                                                            "unique", "model_hash")}, source=stage)
                else:
                    ctx.report(f"  {ds.id}: solving k = {k} ({h['family']}) ...")
                    model = model or ExactModel(read_full(ctx, ds).without_self_loops())
                    rep = model.reported_optimum(k, max_optima=int(o.get("max_optima", 10)),
                                                 enum_time_limit=o.get("enum_time_limit", 600.0),
                                                 check_unique=bool(o.get("check_unique", True)))
                    save_model(rep.as_dfg(), dst)
                    save_optima(rep, out / "optima" / ds.id / f"k{k}")
                    done[k] = dict(reported_row(ds.id, rep), source=NAME)
                if k not in W:
                    raise ValueError(f"{ds.id}: the front of s05 does not reach k = {k} ({h['family']})")
                if int(done[k]["w_star"]) != W[k]:
                    raise ValueError(f"{ds.id}: W*({k}) = {done[k]['w_star']}, front {W[k]}")
            r = done[k]
            w_star, w_h = int(r["w_star"]), int(h["W"])
            if w_star < w_h:
                raise ValueError(f"{ds.id} {h['family']}: W(H) = {w_h} above W*({k}) = {w_star}")
            rows.append({"dataset": ds.id, "family": h["family"], "k": k, "w_heur": w_h, "w_star": w_star,
                         "gap_w": w_star - w_h, "rel_gap": float(Fraction(w_star - w_h, w_star)),
                         **{c: r.get(c) for c in ("n_optima", "optima_complete", "route", "unique", "model_hash",
                                                  "source")}})
        ctx.report(f"  {ds.id}: budgets {sorted(done)}")
    write_csv(out / "equal_budget.csv", rows, COLUMNS)
    return {"rows": len(rows)}
