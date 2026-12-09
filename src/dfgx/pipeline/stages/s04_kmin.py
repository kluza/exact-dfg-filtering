"""s04: the minimum sound DFG: k_min and W*(k_min) (lexicographic MILP, certified), the number of
optima at k_min and the reported model (the canonical optimum).

W*(k_min) is confirmed by the fixed-budget model at k_min, whose coefficients are only the edge
weights: the objective of the lexicographic model has coefficients as large as the total weight,
and the solver computes its dual bound in floating-point arithmetic. Also the LP bound of the
minimum-size model (objective Σx) with and without the degree cuts (:func:`dfgx.diagnostics.lp_bound`).
"""
from __future__ import annotations

from ...diagnostics import lp_bound
from ...exact import ExactModel
from .common import configure, read_full, reported_row, save_model, save_optima, write_csv

NAME = "s04_kmin"
DEPENDS = ("s02_facts",)
CONFIG = ("solver", "optima")
VERSION = 1
COLUMNS = ["dataset", "k", "w_star", "n_optima", "optima_complete", "route", "unique", "model_hash", "certified",
           "confirmed_fixed_k", "time_lexico", "lp_bound_cuts", "lp_bound_nocuts", "seconds"]


def inputs(ctx):
    return [ctx.cfg.path(ds.dfg) for ds in ctx.cfg.datasets]


def run(ctx, out):
    configure(ctx)
    o = ctx.cfg.section("optima")
    rows = []
    for ds in ctx.cfg.datasets:
        ctx.report(f"  {ds.id}: solving k_min ...")
        model = ExactModel(read_full(ctx, ds).without_self_loops())
        lex = model.kmin_lexico()
        fixed = model.fixed_k(lex.k)
        if fixed.W != lex.W:
            raise ValueError(f"{ds.id}: W*(k_min) = {lex.W} from the lexicographic model, {fixed.W} from the "
                             f"fixed-budget model at k_min = {lex.k}")
        rep = model.reported_optimum(lex.k, max_optima=int(o.get("max_optima", 10)),
                                     enum_time_limit=o.get("enum_time_limit", 600.0),
                                     check_unique=bool(o.get("check_unique", True)), start=lex)
        save_model(rep.as_dfg(), out / "models" / ds.id / "OM.tgf")
        save_optima(rep, out / "optima" / ds.id / "kmin")
        lp = {c: lp_bound(model if c else ExactModel(read_full(ctx, ds).without_self_loops(), tighten=False))
              for c in (True, False)}
        if lp[True]["lp_bound"] > lex.k + 1e-6 or lp[False]["lp_bound"] > lex.k + 1e-6:
            raise ValueError(f"{ds.id}: LP bound above k_min = {lex.k}: {lp[True]['lp_bound']}, {lp[False]['lp_bound']}")
        rows.append(reported_row(ds.id, rep, certified=lex.certified, confirmed_fixed_k=fixed.certified,
                                 time_lexico=round(lex.time_build + lex.time_run, 3),
                                 lp_bound_cuts=lp[True]["lp_bound"], lp_bound_nocuts=lp[False]["lp_bound"]))
        ctx.report(f"  {ds.id}: k_min = {rep.k}, W* = {rep.W}, optima {rep.n_optima}"
                   f"{'' if rep.optima_complete else '+'}")
    write_csv(out / "kmin.csv", rows, COLUMNS)
    return {"datasets": len(rows)}
