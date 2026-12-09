"""s06: the knee models, the canonical optima at the knees of the front (s05).

Two knee models, one per window of s05: OKnee3 at the knee k* of the main window (mean degree at
most 3, :func:`dfgx.frontier.k_max`) and OKnee4 at the knee of the wide window (up to 2(|V| - 1)
edges, mean degree below 4, :func:`dfgx.frontier.k_max_wide`). At each knee the reported model (the
canonical optimum) and the number of optima, as in s04. A knee is never an end of its window, so
never k_min; a knee equal to the other knee reuses its model. W*(k) must equal the front of s05.
"""
from __future__ import annotations

import shutil

from ...exact import ExactModel
from .common import (
    configure,
    read_csv,
    read_full,
    reported_row,
    save_model,
    save_optima,
    write_csv,
)

NAME = "s06_knee"
DEPENDS = ("s02_facts", "s05_frontier")
CONFIG = ("solver", "optima")
VERSION = 2
COLUMNS = ["dataset", "model", "window", "k", "k_max", "w_star", "n_optima", "optima_complete", "route", "unique",
           "model_hash", "front_w_star", "seconds"]
MODEL = "OKnee3"                 # the knee model of the main window
FOLDER = "knee"
MODEL4 = "OKnee4"               # the knee model of the wide window
# knee model -> (window of s05, folder of its optima)
MODELS = {MODEL: ("main", FOLDER), MODEL4: ("wide", "knee4")}


def inputs(ctx):
    return [ctx.cfg.path(ds.dfg) for ds in ctx.cfg.datasets]


def front_w(ctx, ds_id) -> dict[int, int]:
    return {int(r["k"]): int(r["W"]) for r in read_csv(ctx.stage_dir("s05_frontier") / "pareto" / f"{ds_id}.csv")}


def knees(ctx, window: str = "main") -> dict[str, dict]:
    """The knee of every dataset in a window of s05: ``{"k_star": int | None, "k_max": int}``."""
    out = {}
    for r in read_csv(ctx.stage_dir("s05_frontier") / "knees.csv"):
        if r["window"] == window:
            out[r["dataset"]] = {"k_star": int(r["k_star"]) if r["k_star"] else None, "k_max": int(r["k_max"])}
    return out


def knee_rows(ctx, model: str | None = None) -> list[dict]:
    """Rows of ``knee.csv``, of one knee model or of all."""
    return [r for r in read_csv(ctx.stage_dir(NAME) / "knee.csv") if model is None or r["model"] == model]


def run(ctx, out):
    configure(ctx)
    kn = {m: knees(ctx, w) for m, (w, _) in MODELS.items()}
    o = ctx.cfg.section("optima")
    rows, no_knee = [], []
    for ds in ctx.cfg.datasets:
        done = {}                           # k -> (model, row) solved for this dataset
        for name, (window, folder) in MODELS.items():
            k = kn[name][ds.id]["k_star"]
            if k is None:                  # a window without a knee (fewer than 3 points or no point above the chord)
                no_knee.append(f"{ds.id} ({window})")
                ctx.report(f"  {ds.id}: no knee in the {window} window")
                continue
            dst = out / "models" / ds.id / f"{name}.tgf"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if k in done:
                other, prev = done[k]
                shutil.copy(out / "models" / ds.id / f"{other}.tgf", dst)
                src = out / "optima" / ds.id / MODELS[other][1]
                if src.exists():
                    shutil.copytree(src, out / "optima" / ds.id / folder)
                row = dict(prev)
            else:
                ctx.report(f"  {ds.id}: solving {name} (k* = {k}, {window} window) ...")
                model = ExactModel(read_full(ctx, ds).without_self_loops())
                rep = model.reported_optimum(k, max_optima=int(o.get("max_optima", 10)),
                                             enum_time_limit=o.get("enum_time_limit", 600.0),
                                             check_unique=bool(o.get("check_unique", True)))
                save_model(rep.as_dfg(), dst)
                save_optima(rep, out / "optima" / ds.id / folder)
                row = reported_row(ds.id, rep)
            row.update(model=name, window=window, k_max=kn[name][ds.id]["k_max"])
            row["front_w_star"] = front_w(ctx, ds.id).get(k)
            if row["front_w_star"] is None or int(row["w_star"]) != row["front_w_star"]:
                raise ValueError(f"{ds.id}: W*({k}) = {row['w_star']}, front {row['front_w_star']}")
            done.setdefault(k, (name, row))
            rows.append(row)
            ctx.report(f"  {ds.id}: {name} k* = {k}, W* = {row['w_star']}, optima {row['n_optima']}"
                       f"{'' if str(row['optima_complete']) == 'True' else '+'}")
    write_csv(out / "knee.csv", rows, COLUMNS)
    return {"models": len(rows), "no_knee": no_knee}
