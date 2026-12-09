"""s08_fitness: alignment fitness of every model of every event log, on all its traces.

Models: the slots of :mod:`.slots` (heuristics, OM, OKnee3, OKnee4, exact model at every
heuristic's budget) with their alternative optima when ``quality.optima`` is true (ranges over optima).
Each model is evaluated with both settings of ``evaluation.self_loops``
(:func:`.slots.evaluated_model`): the setting of the article in ``fitness.csv``, the other one in
``fitness_alt.csv`` (robustness check; ``model_hash`` is the filtered model, ``eval_hash`` the
evaluated one). Each distinct evaluated model (SHA-256 of its canonical TGF) is computed once
per log, in a fresh subprocess, with the cache ``cache/fitness/<id>.jsonl`` keyed by model,
variants, metric version and pm4py version (:mod:`dfgx.quality.runner`); ``execution.fitness_workers`` run at
once. Gates: every log induces exactly its full DFG (gate 2) and every model is a sound
spanning sub-DFG of it. A log that fails its gate is recorded in ``logs.csv`` and skipped, so
the other logs are still computed (verify fails on it); a model outside its DFG or a failed
computation stops the stage after the other logs are done; a time-out is recorded (the table
shows "---" and verify reports it). ``python -m dfgx.pipeline logs`` checks the logs alone.
"""
from __future__ import annotations

from fractions import Fraction

from ...io.tgf import model_hash
from ...quality import GateError, check_model, run_fitness_many
from .common import read_full, write_csv
from .slots import SLOT_COLUMNS, evaluated_model, log_variants, self_loop_policies, slot_models, slot_rows, slots

NAME = "s08_fitness"
DEPENDS = ("s02_facts", "s03_heuristics", "s04_kmin", "s06_knee", "s07_equal_budget")
CONFIG = ("quality", "evaluation")
CODE_EXTRA = ("quality/worker.py",)      # run as a subprocess by dfgx.quality.runner
VERSION = 1
LOG_COLUMNS = ["dataset", "log", "log_sha256", "lifecycle", "variants_hash", "traces", "variants", "events",
               "events_without_name", "events_filtered_lifecycle", "empty_traces", "traces_repeat", "variants_repeat",
               "relations", "relations_repeat", "matches_dfg", "error"]


def repeats(variants) -> dict:
    """Traces and variants with a directly repeated activity (a self-loop of the full DFG), and the
    directly-follows relations of the log (with the terminals) that are such repetitions."""
    out = {"traces_repeat": 0, "variants_repeat": 0, "relations": 0, "relations_repeat": 0}
    for v, n in variants.items():
        r = sum(1 for a, b in zip(v, v[1:]) if a == b)
        out["relations"] += n * (len(v) + 1)
        out["relations_repeat"] += n * r
        if r:
            out["traces_repeat"] += n
            out["variants_repeat"] += 1
    return out
MODEL_COLUMNS = ["dataset", "model_hash", "k", "W", "path"]
FITNESS_COLUMNS = ["dataset", "model_hash", "self_loops", "eval_hash", "status", "log_fitness", "cost", "bwc", "trace_fitness",
                   "trace_fitness_num", "trace_fitness_den", "n_variants", "n_traces", "seconds", "cached",
                   "pm4py_version", "metric_version", "error"]


def evaluated(ctx):
    return ctx.cfg.evaluated()


def inputs(ctx):
    return [p for ds in evaluated(ctx) for p in (ctx.cfg.path(ds.dfg), ctx.cfg.log_path(ds))]


def run(ctx, out):
    q = ctx.cfg.section("quality")
    workers = int(ctx.cfg.section("execution").get("fitness_workers", 1))
    timeout = float(q.get("timeout", 14400.0))
    policies = self_loop_policies(ctx)
    log_rows, slot_out, model_out, failed, missing = [], [], [], [], []
    fit_out = {p: [] for p in policies}
    for ds in evaluated(ctx):
        if not ctx.cfg.log_path(ds).exists():
            missing.append(ds.id)
            ctx.report(f"  {ds.id}: log {ds.log} missing")
            continue
        try:
            variants, rep, vhash = log_variants(ctx, ds)
        except GateError as exc:
            log_rows.append({"dataset": ds.id, "log": ds.log, "log_sha256": ctx.file_sha(ctx.cfg.log_path(ds)),
                             "lifecycle": ds.lifecycle, "matches_dfg": False, "error": str(exc)})
            ctx.report(f"  {ds.id}: the log does not induce the full DFG, skipped: {exc}")
            continue
        log_rows.append({"dataset": ds.id, "log": ds.log, "log_sha256": rep["log_sha256"], "lifecycle": ds.lifecycle,
                         "variants_hash": vhash, "traces": sum(variants.values()), "variants": len(variants),
                         **{k: rep[k] for k in ("events", "events_without_name", "events_filtered_lifecycle",
                                                "empty_traces")}, **repeats(variants), "matches_dfg": True})
        sl = slots(ctx, ds)
        sm = slot_models(sl, bool(q.get("optima", True)))
        full = read_full(ctx, ds)
        bad = []
        for h, m in sm.models.items():
            try:
                check_model(m, full)
            except GateError as exc:
                bad.append(f"{ds.id}, model {sm.files[h]}: {exc}")
        if bad:
            failed += bad
            continue
        slot_out += slot_rows(sl, sm, ctx.results)
        canonical = {hs[0] for hs in sm.slot_hashes.values()}
        order = sorted(sm.models, key=lambda h: (h not in canonical, list(sm.models).index(h)))
        for h in order:
            m = sm.models[h]
            model_out.append({"dataset": ds.id, "model_hash": h, "k": m.edge_count, "W": m.total_weight(),
                              "path": sm.files[h].relative_to(ctx.results).as_posix()})

        for policy in policies:
            def progress(n, total, row, ds_id=ds.id, policy=policy):
                ctx.report(f"    {ds_id} ({policy}): {n}/{total} {row['status']} {row.get('log_fitness', '')}")
            ev = {h: evaluated_model(sm.models[h], full, policy) for h in order}
            rows = run_fitness_many([({"dataset": ds.id}, ev[h]) for h in order], variants, log_hash=vhash,
                                    cache=ctx.cache("fitness") / f"{ds.id}.jsonl", timeout=timeout, workers=workers,
                                    report=progress)
            for h, r in zip(order, rows):
                if r["status"] == "error":
                    failed.append(f"{ds.id} {h[:12]} ({policy}): {r.get('error')}")
                if r["status"] == "ok" and float(1 - Fraction(r["cost"], r["bwc"])) != r["log_fitness"]:
                    failed.append(f"{ds.id} {h[:12]} ({policy}): log_fitness is not 1 - cost / bwc")
                fit_out[policy].append({"dataset": ds.id, "model_hash": h, "self_loops": policy,
                                        "eval_hash": model_hash(ev[h]), **{c: r.get(c) for c in FITNESS_COLUMNS[4:]}})
            n_ok = sum(r["status"] == "ok" for r in rows)
            ctx.report(f"  {ds.id} ({policy}): {len(sl)} slots, {len(order)} models, {n_ok} ok, "
                       f"{sum(r['cached'] for r in rows)} from the cache")
    write_csv(out / "logs.csv", log_rows, LOG_COLUMNS)
    write_csv(out / "slots.csv", slot_out, SLOT_COLUMNS)
    write_csv(out / "models.csv", model_out, MODEL_COLUMNS)
    write_csv(out / "fitness.csv", fit_out[policies[0]], FITNESS_COLUMNS)
    write_csv(out / "fitness_alt.csv", fit_out[policies[1]], FITNESS_COLUMNS)
    if failed:
        raise RuntimeError(f"{len(failed)} models outside their DFG or fitness computations failed: "
                           + "; ".join(failed[:5]))
    return {"logs": len(log_rows), "logs_missing": missing,
            "logs_failing_gate": [r["dataset"] for r in log_rows if not r["matches_dfg"]],
            "self_loops": policies[0], "models": len(fit_out[policies[0]]),
            "ok": {p: sum(r["status"] == "ok" for r in fit_out[p]) for p in policies},
            "timeouts": {p: sum(r["status"] == "timeout" for r in fit_out[p]) for p in policies}, "workers": workers}
