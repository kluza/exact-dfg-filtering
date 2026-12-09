"""s15: the gates of the pipeline on the current results.

1. input files of [1] match their pinned SHA-256 (stage s01);
2. every evaluated log induces exactly its full DFG of [1] (s08_fitness); a configured log
   that is missing fails in the full mode and is a note in the quick mode;
3. G, TWE, TWE+G and SMf+G equal the published models of [1] on the real-life logs;
4. every exact model (s04, s06, s07) is a sound spanning sub-DFG of the full DFG without
   self-loops, has the edge count of its budget, and its weight equals the certified W*(k); the
   reported model is the canonical one among the optima listed;
5. every front has consecutive budgets, strictly increasing and certified W*, and starts at
   k_min and W*(k_min) of s04;
6. every metric comes from the current models: the model hashes of s08 are those of the
   model files; fitness rows (both self-loop settings) have the current metric and pm4py
   versions; Entropia rows have the current jars, jbpt commit, PNML translation, maxn and skips; every reported
   model of a slot has its fitness in both settings; Entropia results with ``error`` or ``eig_failed``, or Entropia unavailable while
   enabled, fail in the full mode and are notes in the quick mode; ``too_large``,
   ``timeout`` and a disabled Entropia are notes;
7. every table and ``numbers.tex`` passes the round trip against its stored data and equals the
   data computed again from the results; every macro of ``config/article_macros.txt`` is in
   ``numbers.tex`` (a note in the quick mode and when the solve times or Entropia are disabled);
8. the figure inputs pass their consistency checks strictly (s12);
9. the solve times: every run at gap 0 certified with the known W* (the first stage of the
   two-stage alternative: with the known k_min); a censored run and ``runtime.enabled = false``
   are notes;
10. every knee model (s06) is at the knee of its window (OKnee3: main, OKnee4: wide) of its front
    (s05), and every window with a knee has its model.

Writes ``report.md`` and ``verify.json``; fails if any gate fails.
"""
from __future__ import annotations

import dataclasses
import tempfile
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

from ...exact.optimum_choice import set_score
from ...io.tgf import model_hash
from ...quality import METRIC_VERSION
from ...quality.entropia.inputs import TRANSLATION
from ...quality.entropia.runner import ENTROPIA_JAR
from ...report import check as roundtrip_check
from ...report import dumps, loads
from ...soundness import is_sound, is_spanning_subgraph
from .common import (
    as_bool,
    by_id,
    load_model,
    read_csv,
    read_full,
    read_json,
    write_json,
)
from .s13_runtime import HEURISTICS as HEURISTIC_TIMES
from .s06_knee import MODELS as KNEE_MODELS
from .s06_knee import knees
from .s14_tables_figures import GENERATORS
from .s14_tables_figures import build as s12_build
from .slots import read_slots

NAME = "s15_verify"
DEPENDS = ("s01_data", "s02_facts", "s03_heuristics", "s04_kmin", "s06_knee", "s05_frontier", "s07_equal_budget", "s08_fitness", "s09_entropia", "s11_analysis", "s12_fig_inputs", "s13_runtime",
           "s14_tables_figures")
CONFIG = ("entropia", "evaluation")
CODE_EXTRA = ("figures",)      # as s14_tables_figures, whose outputs it checks
VERSION = 2


def inputs(ctx):
    return []


def exact_slots(ctx):
    """Every exact model folder: (stage, dataset, reported model file, optima folder, row of the stage)."""
    for r in read_csv(ctx.stage_dir("s04_kmin") / "kmin.csv"):
        base = ctx.stage_dir("s04_kmin")
        yield "s04_kmin", r["dataset"], base / "models" / r["dataset"] / "OM.tgf", \
            base / "optima" / r["dataset"] / "kmin", r
    for r in read_csv(ctx.stage_dir("s06_knee") / "knee.csv"):
        base = ctx.stage_dir("s06_knee")
        yield "s06_knee", r["dataset"], base / "models" / r["dataset"] / f"{r['model']}.tgf", \
            base / "optima" / r["dataset"] / KNEE_MODELS[r["model"]][1], r
    seen = set()
    for r in read_csv(ctx.stage_dir("s07_equal_budget") / "equal_budget.csv"):
        if (r["dataset"], r["k"]) in seen:
            continue
        seen.add((r["dataset"], r["k"]))
        base = ctx.stage_dir("s07_equal_budget")
        yield "s07_equal_budget", r["dataset"], base / "models" / r["dataset"] / f"k{r['k']}.tgf", \
            base / "optima" / r["dataset"] / f"k{r['k']}", r


def gate_exact_models(ctx, fronts: dict) -> tuple[list[str], int]:
    """Gate 4: every reported model and every optimum found has the edge count of its budget and
    the weight W*(k) of its stage, is a sound spanning sub-DFG of the full DFG without self-loops,
    and agrees with the front where the front reaches k; the number of optima files is the
    number of optima recorded."""
    datasets = {d.id: d for d in ctx.cfg.datasets}
    fulls = {d: read_full(ctx, ds).without_self_loops() for d, ds in datasets.items()}
    problems, n = [], 0
    for stage, d, reported, folder, row in exact_slots(ctx):
        k, w_star = int(row["k"]), int(row["w_star"])
        optima = sorted(folder.glob("*.tgf")) if folder.exists() else []
        if row.get("n_optima") and len(optima) != int(row["n_optima"]):
            problems.append(f"{stage}/{d} k={k}: {len(optima)} optima files, {row['n_optima']} recorded")
        if fronts[d].get(k) and w_star != fronts[d][k][0]:
            problems.append(f"{stage}/{d}: W*({k}) = {w_star}, the front has {fronts[d][k][0]}")
        if str(row.get("unique")) == "False":
            problems.append(f"{stage}/{d} k={k}: another optimum has the score of the reported model, so the "
                            "canonical optimum is not determined")
        if optima and reported.exists():
            scores = {p.name: set_score(load_model(p).edges) for p in optima}
            mine = set_score(load_model(reported).edges)
            if mine < max(scores.values()) or (as_bool(row.get("optima_complete")) and mine not in scores.values()):
                problems.append(f"{stage}/{d} k={k}: the reported model (score {mine}) is not the canonical one "
                                f"among the optima listed (largest score {max(scores.values())})")
        for path in (reported, *optima):
            n += 1
            if not path.exists():
                problems.append(f"{stage}/{d}: {path.name} missing")
                continue
            m = load_model(path)
            where = f"{stage}/{d}/{path.relative_to(ctx.stage_dir(stage)).as_posix()}"
            if m.edge_count != k:
                problems.append(f"{where}: {m.edge_count} edges, budget {k}")
            if m.total_weight() != w_star:
                problems.append(f"{where}: W = {m.total_weight()}, W*({k}) = {w_star}")
            if not is_sound(m) or not is_spanning_subgraph(m, fulls[d]):
                problems.append(f"{where}: not a sound spanning sub-DFG")
    return problems, n


def missing_macros(ctx) -> list[str]:
    """The macros of ``config/article_macros.txt`` that ``numbers.tex`` lacks: an error in the full
    mode, unless the solve times or Entropia were disabled on purpose (then a note)."""
    from .s14_tables_figures import article_macros
    stored = loads((ctx.stage_dir("s14_tables_figures") / "numbers.json").read_text(encoding="utf-8"))["macros"]
    return [n for n in article_macros(ctx) if n not in stored]


def gate_regenerate(ctx) -> list[str]:
    """Gate 7, second part: s11 and s12 computed again from the results write the same files,
    and the data of every table and of ``numbers.tex`` computed again equals the stored data."""
    from . import s11_analysis, s12_fig_inputs
    problems = []
    quiet = dataclasses.replace(ctx, report=lambda m: None)
    with tempfile.TemporaryDirectory() as tmp:
        for mod in (s11_analysis, s12_fig_inputs):
            again = Path(tmp) / mod.NAME
            again.mkdir()
            try:
                mod.run(quiet, again)
            except Exception as exc:                  # noqa: BLE001 - reported as a problem of the gate
                problems.append(f"{mod.NAME}: computed again, it fails: {type(exc).__name__}: {exc}")
                continue
            stored = ctx.stage_dir(mod.NAME)
            for f in sorted(p for p in again.rglob("*") if p.is_file()):
                rel = f.relative_to(again)
                if not (stored / rel).exists() or (stored / rel).read_bytes() != f.read_bytes():
                    problems.append(f"{mod.NAME}/{rel.as_posix()}: differs from the file computed again")
    for gen, data in s12_build(quiet).items():
        stored = ctx.stage_dir("s14_tables_figures") / f"{gen.FILE}.json"
        if not stored.exists() or stored.read_text(encoding="utf-8") != dumps(data):
            problems.append(f"{gen.FILE}.json: differs from the data computed again from the results")
    return problems


def gate_fronts(ctx, datasets) -> tuple[list[str], dict]:
    fronts = {d: {int(r["k"]): (int(r["W"]), as_bool(r["certified"]))
                  for r in read_csv(ctx.stage_dir("s05_frontier") / "pareto" / f"{d}.csv")} for d in datasets}
    kmin = by_id(read_csv(ctx.stage_dir("s04_kmin") / "kmin.csv"))
    problems = []
    for d, pts in fronts.items():
        ks = sorted(pts)
        if ks != list(range(ks[0], ks[-1] + 1)):
            problems.append(f"{d}: budgets not consecutive")
        if any(pts[b][0] <= pts[a][0] for a, b in pairwise(ks)):
            problems.append(f"{d}: W* not strictly increasing")
        if not all(c for _, c in pts.values()):
            problems.append(f"{d}: uncertified points")
        if (ks[0], pts[ks[0]][0]) != (int(kmin[d]["k"]), int(kmin[d]["w_star"])):
            problems.append(f"{d}: front starts at {ks[0]}, s04 has k_min {kmin[d]['k']}")
    return problems, fronts


def gate_quality(ctx, full_mode: bool, notes: list[str]) -> tuple[list[str], list[str]]:
    """(problems of gate 2, problems of gate 6)."""
    s08 = ctx.stage_dir("s08_fitness")
    logs = by_id(read_csv(s08 / "logs.csv"))
    g2 = [f"{d}: the log does not induce the full DFG ({r.get('error') or ''})" for d, r in logs.items()
          if not as_bool(r["matches_dfg"])]
    missing = [ds.id for ds in ctx.cfg.evaluated() if ds.id not in logs]
    if missing:
        (g2 if full_mode else notes).append(f"logs missing (no quality values): {', '.join(missing)}")

    g6 = []
    for r in read_csv(s08 / "models.csv"):
        if model_hash(load_model(ctx.results / r["path"])) != r["model_hash"]:
            g6.append(f"{r['dataset']} {r['path']}: the file is not the model evaluated")
    pm4py = version("pm4py")
    for name in ("fitness.csv", "fitness_alt.csv"):
        fit = {(r["dataset"], r["model_hash"]): r for r in read_csv(s08 / name)}
        for key, r in fit.items():
            if r["status"] == "ok" and (r["metric_version"] != METRIC_VERSION or r["pm4py_version"] != pm4py):
                g6.append(f"{name} {key[0]} {key[1][:12]}: fitness from {r['metric_version']} / pm4py {r['pm4py_version']}")
        timeouts = 0
        for s in read_slots(s08):
            canonical = fit.get((s["dataset"], s["model_hash"]))
            if canonical is None or canonical["status"] != "ok":
                g6.append(f"{name} {s['dataset']} {s['slot']}: no fitness for the reported model "
                          f"({canonical['status'] if canonical else 'not evaluated'})")
            timeouts += sum(1 for h in s["models"][1:] if fit.get((s["dataset"], h), {}).get("status") == "timeout")
        if timeouts:
            notes.append(f"{name}: {timeouts} alternative optima reached the time limit (ranges are partial)")

    setup = read_json(ctx.stage_dir("s09_entropia") / "setup.json")
    if not setup["enabled"]:
        notes.append("Entropia disabled (entropia.enabled = false): no precision values")
    elif not setup["available"]:
        (g6 if full_mode else notes).append(f"Entropia enabled but {setup['reason']}")
    else:
        e = ctx.cfg.section("entropia")
        translation = f"{TRANSLATION}, pm4py {pm4py}"
        statuses = {}
        rows = [r for name in ("precision.csv", "precision_alt.csv")
                for r in read_csv(ctx.stage_dir("s09_entropia") / name)]
        for r in rows:
            statuses[r["status"]] = statuses.get(r["status"], 0) + 1
            if r["status"] in ("ok", "empty_intersection") and (
                    r["dense_jar_sha256"] != setup["dense_jar_sha256"] or r["jbpt_commit"] != setup["jbpt_commit"]
                    or r["entropia_jar_sha256"] != setup["entropia_files_sha256"].get(ENTROPIA_JAR)
                    or r["translation"] != translation
                    or int(r["maxn"]) != int(e.get("maxn", 6000)) or int(r["skips"]) != int(e.get("skips", 3))):
                g6.append(f"{r['dataset']} {r['model_hash'][:12]}: Entropia row from another setup")
            if r["status"] in ("error", "eig_failed"):
                msg = f"{r['dataset']} {r['model_hash'][:12]}: Entropia {r['status']} {r['detail'][:120]}"
                (g6 if full_mode else notes).append(msg)
        limits = {k: v for k, v in statuses.items() if k in ("too_large", "timeout")}
        if limits:
            notes.append("Entropia beyond its limits (---): " + ", ".join(f"{k} {v}" for k, v in sorted(limits.items())))
    return g2, g6


def gate_runtime(ctx, notes: list[str]) -> list[str]:
    if not read_json(ctx.stage_dir("s13_runtime") / "summary.json").get("enabled", True):
        notes.append("solve times not measured (runtime.enabled = false): the runtime table and the times of the minimum table are empty")
    problems, censored = [], 0
    for r in read_csv(ctx.stage_dir("s13_runtime") / "runs.csv"):
        if r["problem"] in HEURISTIC_TIMES:            # the heuristics: no solver, nothing to certify
            continue
        if r["status"] == "time_limit":
            censored += 1
        elif float(r["gap"]) == 0 and r["problem"] == "minsize":
            if not as_bool(r["certified"]) or int(r["k_found"]) != int(r["k"]):
                problems.append(f"{r['dataset']} minsize cuts={r['cuts']}: run not certified at k_min")
        elif float(r["gap"]) == 0 and (not as_bool(r["certified"]) or int(r["W"]) != int(r["w_star"])):
            problems.append(f"{r['dataset']} {r['problem']} cuts={r['cuts']}: run not certified at W*")
    if censored:
        notes.append(f"solve times: {censored} configurations reached the time limit (times are lower bounds)")
    return problems


def run(ctx, out):
    results: dict[str, list[str]] = {}
    notes: list[str] = []
    full_mode = ctx.cfg.mode == "full"
    datasets = {d.id: d for d in ctx.cfg.datasets}

    results["1 input files of [1]"] = []          # s01 fails on any mismatch; reaching here means it passed
    g2, g6 = gate_quality(ctx, full_mode, notes)
    results["2 logs induce the full DFGs"] = g2

    bad = [f"{r['dataset']}/{r['family']}" for r in read_csv(ctx.stage_dir("s03_heuristics") / "heuristics.csv")
           if datasets[r["dataset"]].group == "real" and r["family"] != "SMf" and not as_bool(r["ref1_identical"])]
    results["3 heuristics equal [1]"] = [f"{x} differs from the published model" for x in bad]

    problems5, fronts = gate_fronts(ctx, datasets)
    problems, n = gate_exact_models(ctx, fronts)
    results[f"4 exact models ({n})"] = problems
    results["5 fronts"] = problems5
    results["6 metrics from the current models"] = g6

    problems = []
    for gen in GENERATORS:
        problems += [f"{gen.FILE}: {p}" for p in roundtrip_check(gen, ctx.stage_dir("s14_tables_figures"))]
    problems += gate_regenerate(ctx)
    missing = missing_macros(ctx)
    if missing:
        rt = read_json(ctx.stage_dir("s13_runtime") / "summary.json").get("enabled", True)
        ent = read_json(ctx.stage_dir("s09_entropia") / "setup.json")["enabled"]
        note = f"{len(missing)} macros of the article not computed: {', '.join(missing[:8])}"
        if full_mode and rt and ent:
            problems.append(note)
        elif full_mode:
            notes.append(note + " (solve times or Entropia disabled)")
        else:
            notes.append(note + " (quick mode)")
    results["7 tables and numbers: round trip, computed again from the results"] = problems

    checks = read_json(ctx.stage_dir("s12_fig_inputs") / "checks.json")
    results["8 figure inputs"] = checks["errors"] + checks["warnings"]
    results["9 solve times"] = gate_runtime(ctx, notes)

    kn, problems = {m: knees(ctx, w) for m, (w, _) in KNEE_MODELS.items()}, []
    for r in read_csv(ctx.stage_dir("s06_knee") / "knee.csv"):
        k_star = kn[r["model"]].get(r["dataset"], {}).get("k_star")
        if k_star is None or int(r["k"]) != k_star or int(r["w_star"]) != fronts[r["dataset"]][k_star][0]:
            problems.append(f"{r['dataset']}: {r['model']} at k = {r['k']}, knee of the front {k_star}")
    have = {(r["dataset"], r["model"]) for r in read_csv(ctx.stage_dir("s06_knee") / "knee.csv")}
    for m in KNEE_MODELS:
        for d, k in kn[m].items():
            if k["k_star"] is not None and (d, m) not in have:
                problems.append(f"{d}: knee {k['k_star']} in its window, but no model {m}")
    results["10 knee models at the knee"] = problems

    failed = {g: p for g, p in results.items() if p}
    lines = [f"# Verify ({ctx.cfg.mode} mode)", ""]
    for g, p in results.items():
        lines.append(f"- {'FAIL' if p else 'ok'}: {g}")
        lines += [f"  - {x}" for x in p[:20]]
    lines += [f"- note: {x}" for x in notes]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "verify.json", {"mode": ctx.cfg.mode, "gates": results, "notes": notes, "passed": not failed})
    for line in lines[2:]:
        ctx.report("  " + line)
    if failed:
        raise ValueError(f"gates failed: {', '.join(failed)}")
    return {"passed": True, "gates": len(results), "notes": len(notes)}
