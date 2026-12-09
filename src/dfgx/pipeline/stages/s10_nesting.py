"""s10_nesting: are the optimal edge sets of consecutive budgets nested? (The nesting question of the article, on the logs.)

For every budget k of the main knee window [k_min, k_max] (s05) the canonical optimum OPT(k)
(the second MILP stage, :meth:`dfgx.exact.ExactModel.canonical_optimum`, at the certified W*(k)
of the front) and, for each consecutive pair, whether OPT(k) ⊆ OPT(k + 1) and how many edges
differ. Another choice among several optima could nest where the canonical ones do not, so the
result is "for the canonical optima".

The canonical optima are cached in ``cache/nesting/<id>.jsonl`` by DFG, budget, W*, the code of
:mod:`dfgx.exact` and the HiGHS version (resumable). Datasets are solved in order of the number of
edges, so the largest comes last; the datasets in ``[nesting] exclude`` are left out (BPIC 2015,
whose 193 canonical optima would take about a day).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from ...exact import ExactModel, highs_version
from ...io.tgf import model_hash
from ...provenance import package_hash
from .common import by_id, configure, read_csv, read_full, write_csv
from .s06_knee import front_w, knees

NAME = "s10_nesting"
DEPENDS = ("s02_facts", "s05_frontier")
CONFIG = ("solver", "nesting")
VERSION = 1
COLUMNS = ["dataset", "k", "W", "score", "model_hash", "nested_in_next", "removed_next", "added_next", "seconds",
           "cached"]
SUMMARY_COLUMNS = ["dataset", "k_min", "k_max", "budgets", "pairs", "nested", "not_nested", "removed_median",
                   "removed_max"]


def inputs(ctx):
    return [ctx.cfg.path(ds.dfg) for ds in ctx.cfg.datasets]


def _cached(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _median(xs: list[int]):
    s = sorted(xs)
    return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2 if s else None


def run(ctx, out):
    configure(ctx)
    facts = by_id(read_csv(ctx.stage_dir("s02_facts") / "facts.csv"))
    kn = knees(ctx)
    env = {"exact_code": package_hash("exact"), "highs": highs_version()}
    rows, summary = [], []
    exclude = set(ctx.cfg.section("nesting").get("exclude", []))
    order = sorted((d for d in ctx.cfg.datasets if d.id not in exclude), key=lambda d: int(facts[d.id]["n_edges"]))
    for ds in order:
        full = read_full(ctx, ds).without_self_loops()
        dfg_hash = model_hash(full)
        W = front_w(ctx, ds.id)
        k_lo, k_hi = min(W), kn[ds.id]["k_max"]
        cache = ctx.cache("nesting") / f"{ds.id}.jsonl"
        have = {r["k"]: r for r in _cached(cache)
                if r.get("dfg") == dfg_hash and all(r.get(a) == b for a, b in env.items()) and r["W"] == W.get(r["k"])}
        model, sets, mine = None, {}, []
        for k in range(k_lo, k_hi + 1):
            rec = have.get(k)
            cached = rec is not None
            if rec is None:
                model = model or ExactModel(full)
                res = model.canonical_optimum(k, W[k])
                rec = {"dfg": dfg_hash, **env, "k": k, "W": res.W, "score": res.score,
                       "edges": sorted([e.from_vertex.name, e.to_vertex.name] for e in res.edges),
                       "seconds": round(res.time_build + res.time_run, 4)}
                _append(cache, rec)
            sets[k] = {tuple(e) for e in rec["edges"]}
            mine.append({"dataset": ds.id, "k": k, "W": rec["W"], "score": rec["score"],
                         "model_hash": model_hash(full.with_edges(e for e in full.edges
                                                                  if (e.from_vertex.name, e.to_vertex.name) in sets[k])),
                         "seconds": rec["seconds"], "cached": cached})
        for r in mine:
            k = r["k"]
            if k + 1 in sets:
                r["nested_in_next"] = sets[k] <= sets[k + 1]
                r["removed_next"] = len(sets[k] - sets[k + 1])
                r["added_next"] = len(sets[k + 1] - sets[k])
        pairs = [r for r in mine if r.get("nested_in_next") is not None]
        removed = [r["removed_next"] for r in pairs]
        summary.append({"dataset": ds.id, "k_min": k_lo, "k_max": k_hi, "budgets": len(mine), "pairs": len(pairs),
                        "nested": sum(1 for r in pairs if r["nested_in_next"]),
                        "not_nested": sum(1 for r in pairs if not r["nested_in_next"]),
                        "removed_median": _median(removed), "removed_max": max(removed) if removed else None})
        rows += mine
        s = summary[-1]
        ctx.report(f"  {ds.id}: {s['pairs']} pairs, {s['not_nested']} not nested "
                   f"({sum(not r['cached'] for r in mine)} solved)")
    write_csv(out / "nesting.csv", rows, COLUMNS)
    write_csv(out / "summary.csv", summary, SUMMARY_COLUMNS)
    return {"pairs": sum(s["pairs"] for s in summary), "not_nested": sum(s["not_nested"] for s in summary)}
