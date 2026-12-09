"""s13_runtime: solve times of the exact model (the runtime table).

For every dataset: the lexicographic k_min model (objective Λ), the first stage of the two-stage
alternative (fewest edges, objective Σx; :func:`dfgx.diagnostics.min_size`) and the fixed budgets
k_min and k* (knee, s06), with and without the degree cuts, at the gaps of ``runtime.gaps``. The
two-stage time is the first stage plus the fixed budget at k_min. Also the heuristics G, TWE and
TWE+G on the full DFG and SMf+G on the SMf graph (s03; the time of SMf itself, a run of Split Miner's
filter in Java, is not measured): ``warmup`` and ``reps`` runs each, rows with the family as
``problem``.
Each configuration: ``warmup`` runs, then ``reps`` timed runs of ``Highs.run()`` (the model
build is timed separately). At gap 0 every run is certified and must give the known k_min and
W*; at a positive gap (timing mode) the W reached and its loss against the certified W* are
recorded. A run that reaches ``time_limit`` is censored (its time is a lower bound) and ends its
configuration; after ``budget_per_configuration`` seconds of timed runs (and at least three of
them) no further repetition starts. Budgets that coincide (k* = k_min) are measured once. Run on
a quiet machine (the pipeline puts the stage last); HiGHS uses ``solver.threads``.

Timed runs are cached in ``cache/runtime/<id>.jsonl`` by DFG, problem, budget, cuts, gap,
time limit, repetitions, time budget, HiGHS version and options, the code of :mod:`dfgx.exact`
(and of :mod:`dfgx.diagnostics` for the first stage) and the machine, so a change elsewhere in
the code does not repeat a night of measurements.
Summary: per configuration mean, standard deviation, median, min and max; per real-life log
the speed-up of the degree cuts (sum of the median times of the distinct problems without cuts
over the sum with cuts, gap 0; a budget that equals another one counts once; the first stage is
not counted) and the exact Wilcoxon test of the paired sums over the logs.

``runtime.enabled = false`` (e.g. ``--set runtime.enabled=false`` for a run before the night of
measurements) writes empty results: the runtime table shows "---" and verify notes it.
"""
from __future__ import annotations

import json
import os
import statistics
from fractions import Fraction
from pathlib import Path

from ...diagnostics import min_size
from ...exact import ExactModel, TimeLimitError, highs_version, solver_settings
from ...heuristics import greedy, smf_greedy, twe_graph, twe_greedy
from ...io.tgf import model_hash
from ...provenance import machine, package_hash
from ...stats.posthoc import signed_rank
from ...stats.ranks import median
from ..config import digest
from .common import by_id, configure, read_csv, read_full, write_csv, write_json
from .s06_knee import MODEL as KNEE
from .s06_knee import knee_rows

NAME = "s13_runtime"
DEPENDS = ("s02_facts", "s03_heuristics", "s04_kmin", "s06_knee")
CONFIG = ("solver", "runtime")
VERSION = 1
PROBLEMS = ("lex", "minsize", "kmin", "knee")
SPEEDUP_PROBLEMS = ("lex", "kmin", "knee")
HEURISTICS = ("G", "TWE", "TWE+G", "SMf+G")
RUN_COLUMNS = ["dataset", "problem", "k", "cuts", "gap", "phase", "rep", "status", "time_run", "time_build", "k_found",
               "W", "w_star", "w_loss", "certified", "nodes"]
SUMMARY_COLUMNS = ["dataset", "problem", "k", "cuts", "gap", "n", "censored", "mean", "sd", "median", "min", "max",
                   "w_star", "w_loss_max", "w_loss_rel_max"]


def inputs(ctx):
    return [ctx.cfg.path(ds.dfg) for ds in ctx.cfg.datasets]


def exact_code_hash() -> str:
    """Hash of the code of :mod:`dfgx.exact` (comments and docstrings do not count): solve times
    measured with other code are measured again."""
    return package_hash("exact")


def heuristics_code_hash() -> str:
    """Hash of the code of :mod:`dfgx.heuristics` and :mod:`dfgx.model` (the key of the heuristic runs)."""
    return package_hash("heuristics", "model.py")


def time_heuristic(fn, arg, reps: int, warmup: int) -> list[dict]:
    """Warm-up and timed runs of one heuristic (wall time of the call)."""
    import time
    rows = []
    for phase, n in (("warmup", warmup), ("timed", reps)):
        for rep in range(n):
            t0 = time.perf_counter()
            out = fn(arg)
            t = time.perf_counter() - t0
            rows.append({"phase": phase, "rep": rep, "status": "ok", "time_run": t, "time_build": None,
                         "k_found": len({(e.from_vertex, e.to_vertex) for e in out.edges}), "W": None, "w_loss": None,
                         "certified": None, "nodes": None})
    return rows


def diagnostics_code_hash() -> str:
    """Hash of the code of :mod:`dfgx.diagnostics` (part of the key of the first-stage runs only)."""
    return package_hash("diagnostics.py")


def _cache_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _append_all(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        fh.flush()
        os.fsync(fh.fileno())


MIN_TIMED = 3


def measure(model: ExactModel, kind: str, k: int | None, gap: float, w_star: int, reps: int, warmup: int,
            time_limit: float | None, budget: float | None = None) -> list[dict]:
    """Warm-up and timed runs of one configuration (rows without the dataset labels).

    ``budget``: once the timed runs have taken this many seconds, and at least
    :data:`MIN_TIMED` of them are done, no further repetitions start (slow configurations
    without the cuts on the largest logs); the summary reports the number of runs.
    """
    rows = []
    for phase, n in (("warmup", warmup), ("timed", reps)):
        for rep in range(n):
            spent = sum(r["time_run"] for r in rows if r["phase"] == "timed")
            if phase == "timed" and budget is not None and rep >= MIN_TIMED and spent >= budget:
                break
            try:
                if kind == "lex":
                    res = model.kmin_lexico(gap=gap, certify=gap == 0, reference_w=w_star, time_limit=time_limit)
                elif kind == "minsize":
                    res = min_size(model, gap=gap, certify=gap == 0, reference_k=k, time_limit=time_limit)
                else:
                    res = model.fixed_k(k, gap=gap, certify=gap == 0, reference_w=w_star, time_limit=time_limit)
            except TimeLimitError:
                rows.append({"phase": phase, "rep": rep, "status": "time_limit", "time_run": float(time_limit),
                             "time_build": None, "k_found": None, "W": None, "w_loss": None, "certified": False,
                             "nodes": None})
                return rows
            if gap == 0 and kind in ("lex", "minsize") and k is not None and res.k != k:
                raise ValueError(f"{kind} model found k = {res.k}, s04 has k_min = {k}")
            rows.append({"phase": phase, "rep": rep, "status": "ok", "time_run": res.time_run,
                         "time_build": res.time_build, "k_found": res.k, "W": res.W,
                         "w_loss": None if kind == "minsize" else res.w_loss,
                         "certified": res.certified, "nodes": res.node_count})
    return rows


def summarise(runs: list[dict]) -> dict:
    timed = [r for r in runs if r["phase"] == "timed" or r["status"] == "time_limit"]
    t = [r["time_run"] for r in timed]
    censored = any(r["status"] == "time_limit" for r in runs)
    losses = [r["w_loss"] for r in timed if r["w_loss"] is not None]
    return {"n": len(t), "censored": censored, "mean": statistics.fmean(t) if t else None,
            "sd": statistics.stdev(t) if len(t) > 1 else 0.0 if t else None,
            "median": statistics.median(t) if t else None, "min": min(t) if t else None, "max": max(t) if t else None,
            "w_loss_max": max(losses) if losses else None}


def run(ctx, out):
    configure(ctx)
    rt = ctx.cfg.section("runtime")
    reps, warmup = int(rt.get("reps", 10)), int(rt.get("warmup", 1))
    problems = [p for p in rt.get("problems", PROBLEMS)]
    cuts_list = [bool(c) for c in rt.get("cuts", [True, False])]
    gaps = [float(g) for g in rt.get("gaps", [0.0, 1e-4])]
    tl = rt.get("time_limit")
    tl = None if tl in (None, 0) else float(tl)
    budget = rt.get("budget_per_configuration")
    budget = None if budget in (None, 0) else float(budget)
    kmin = by_id(read_csv(ctx.stage_dir("s04_kmin") / "kmin.csv"))
    knee = by_id(knee_rows(ctx, KNEE))         # the knee model of the main window
    env = {"highs": highs_version(), "solver": solver_settings(), "exact_code": exact_code_hash(),
           "machine": digest(machine()), "reps": reps, "warmup": warmup, "time_limit": tl, "budget": budget}
    enabled = bool(rt.get("enabled", True))
    all_runs, summary, new = [], [], 0
    for ds in (ctx.cfg.datasets if enabled else []):
        full = read_full(ctx, ds).without_self_loops()
        dfg_hash = model_hash(full)
        km = kmin[ds.id]
        budgets = {"lex": (int(km["k"]), int(km["w_star"])), "minsize": (int(km["k"]), None),
                   "kmin": (int(km["k"]), int(km["w_star"]))}
        if ds.id in knee:
            budgets["knee"] = (int(knee[ds.id]["k"]), int(knee[ds.id]["w_star"]))
        cache = ctx.cache("runtime") / f"{ds.id}.jsonl"
        cached = _cache_rows(cache)
        for cuts in cuts_list:
            model = None
            done: dict = {}
            for problem in problems:
                if problem not in budgets:          # no knee
                    continue
                k, w_star = budgets[problem]
                kind = problem if problem in ("lex", "minsize") else "fixed"
                for gap in gaps:
                    key = {"dfg": dfg_hash, "kind": kind, "k": k, "cuts": cuts, "gap": gap, **env}
                    if kind == "minsize":
                        key["diagnostics_code"] = diagnostics_code_hash()
                    kd = digest(key)
                    if (kind, k, gap) in done:
                        runs = done[kind, k, gap]
                    else:
                        runs = [r for r in cached if r.get("key") == kd]
                        if not runs:
                            model = model or ExactModel(full, tighten=cuts)
                            runs = [dict(r, key=kd) for r in measure(model, kind, k, gap, w_star, reps, warmup, tl,
                                                                     budget)]
                            _append_all(cache, runs)
                            new += len(runs)
                        done[kind, k, gap] = runs
                    for r in runs:
                        all_runs.append({"dataset": ds.id, "problem": problem, "k": k, "cuts": cuts, "gap": gap,
                                         "w_star": w_star, **{c: r.get(c) for c in RUN_COLUMNS
                                                              if c not in ("dataset", "problem", "k", "cuts", "gap",
                                                                           "w_star")}})
                    s = summarise(runs)
                    s["w_loss_rel_max"] = (s["w_loss_max"] / w_star) if s["w_loss_max"] is not None and w_star else None
                    summary.append({"dataset": ds.id, "problem": problem, "k": k, "cuts": cuts, "gap": gap,
                                    "w_star": w_star, **s})
        from .s03_heuristics import models as heuristic_models
        hm = heuristic_models(ctx, ds)
        full_dfg = read_full(ctx, ds)
        targets = {"G": (greedy, full_dfg), "TWE": (twe_graph, full_dfg), "TWE+G": (twe_greedy, full_dfg),
                   "SMf+G": (smf_greedy, hm["SMf"])}
        hkey = {"heuristics_code": heuristics_code_hash(), "machine": env["machine"], "reps": reps, "warmup": warmup}
        for fam, (fn, arg) in targets.items():
            kd = digest({"dfg": dfg_hash, "kind": "heuristic", "family": fam, **hkey})
            runs = [r for r in cached if r.get("key") == kd]
            if not runs:
                runs = [dict(r, key=kd) for r in time_heuristic(fn, arg, reps, warmup)]
                _append_all(cache, runs)
                new += len(runs)
            k = runs[0]["k_found"]
            for r in runs:
                all_runs.append({"dataset": ds.id, "problem": fam, "k": k, "cuts": None, "gap": 0.0, "w_star": None,
                                 **{c: r.get(c) for c in RUN_COLUMNS
                                    if c not in ("dataset", "problem", "k", "cuts", "gap", "w_star")}})
            summary.append({"dataset": ds.id, "problem": fam, "k": k, "cuts": None, "gap": 0.0, "w_star": None,
                            **summarise(runs), "w_loss_rel_max": None})
        mine = [s for s in summary if s["dataset"] == ds.id and s["cuts"] and s["gap"] == 0]
        ctx.report(f"  {ds.id}: " + ", ".join(f"{s['problem']} {s['mean']:.3f} s" for s in mine))
    write_csv(out / "runs.csv", all_runs, RUN_COLUMNS)
    write_csv(out / "summary.csv", summary, SUMMARY_COLUMNS)
    real = {ds.id for ds in ctx.cfg.real()}
    write_json(out / "summary.json", {"enabled": enabled,
                                      "settings": {**{k: v for k, v in env.items() if k != "machine"},
                                                   "problems": problems, "cuts": cuts_list, "gaps": gaps,
                                                   "machine": machine()},
                                      "speedup": speedups(summary, real, [p for p in problems if p in SPEEDUP_PROBLEMS])})
    if not enabled:
        ctx.report("  solve times not measured (runtime.enabled = false)")
    return {"enabled": enabled, "configurations": len(summary), "new_runs": new}


def distinct(rows: list[dict]) -> list[dict]:
    """The rows of distinct problems: a fixed budget equal to another one (k* = k_min) is one
    problem, measured once and counted once."""
    seen, out = set(), []
    for s in rows:
        key = ("lex" if s["problem"] == "lex" else "fixed", int(s["k"]))
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def speedups(summary: list[dict], real: set[str], problems) -> dict:
    """Speed-up of the degree cuts per real-life log (gap 0): sum of the median times of the
    distinct problems without the cuts over the sum with them; and the Wilcoxon test over logs."""
    med = {(s["dataset"], s["problem"], s["cuts"]): s for s in summary if s["gap"] == 0}
    per = {}
    for ds in sorted(real):
        mine = [p for p in problems if (ds, p, True) in med or (ds, p, False) in med]
        try:
            with_c = distinct([med[ds, p, True] for p in mine])
            without = distinct([med[ds, p, False] for p in mine])
        except KeyError:
            continue
        a = sum(s["median"] for s in with_c)
        b = sum(s["median"] for s in without)
        per[ds] = {"with_cuts": a, "without_cuts": b, "speedup": b / a if a > 0 else None,
                   "censored": any(s["censored"] for s in without + with_c)}
    out = {"per_dataset": per, "n": len(per)}
    if per:
        xs, ys = [per[d]["without_cuts"] for d in per], [per[d]["with_cuts"] for d in per]
        two, one = signed_rank(xs, ys), signed_rank(xs, ys, alternative="greater")
        sp = [Fraction(per[d]["speedup"]) for d in per if per[d]["speedup"] is not None]
        out.update(median_speedup=float(median(sp)) if sp else None, faster=sum(1 for v in sp if v > 1),
                   p_two_sided=str(two.p_value), p_greater=str(one.p_value),
                   censored=sum(1 for v in per.values() if v["censored"]))
    return out
