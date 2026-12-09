"""The models of a log that the quality stages evaluate ("slots") and the logs' trace variants.

A slot is one model of the article for a dataset: a heuristic (G, TWE, TWE+G, SMf, SMf+G,
stage s03), an exact reference model (OM at k_min, the knee models OKnee3 and OKnee4 at the knees
of the main and the wide window; s04, s06) or the exact model at a heuristic's budget (``k<k>``,
s07). Exact slots have the reported model (the canonical optimum) and the alternative optima
that s04, s06 and s07 found, so the article can give the range of a metric over optima. The
variants of a log are cached by the SHA-256 of the log file (reading BPIC 2018 takes minutes).
"""
from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ...io.tgf import model_hash
from ...quality import check_log_matches_dfg, read_variants, variants_hash
from .common import FAMILIES, FILE_NAME, as_bool, by_id, load_model, read_csv, read_full
from .s06_knee import MODELS as KNEE_MODELS
from .s06_knee import knee_rows

REFERENCE_SLOTS = ("OM", *KNEE_MODELS)


@dataclass(frozen=True)
class Slot:
    dataset: str
    slot: str                       # family, OM, OKnee3, OKnee4, or k<k> (equal budget)
    kind: str                       # "heuristic", "reference" or "equal_budget"
    k: int
    W: int
    canonical: Path                 # the reported model
    optima: tuple[Path, ...] = ()   # alternative optima found (may include the canonical one)
    n_optima: int | None = None     # exact if optima_complete, else a lower bound; None for heuristics
    optima_complete: bool | None = None


def _optima(folder: Path) -> tuple[Path, ...]:
    return tuple(sorted(folder.glob("*.tgf"), key=lambda p: int(p.stem))) if folder.exists() else ()


def slots(ctx, ds) -> list[Slot]:
    """All slots of one dataset, in the order heuristics, OM, OKnee3, OKnee4, equal budgets by k."""
    out = []
    s03, s04, s06, s07 = (ctx.stage_dir(n) for n in ("s03_heuristics", "s04_kmin", "s06_knee", "s07_equal_budget"))
    for r in read_csv(s03 / "heuristics.csv"):
        if r["dataset"] == ds.id:
            out.append(Slot(ds.id, r["family"], "heuristic", int(r["k"]), int(r["W"]),
                            s03 / "models" / ds.id / f"{FILE_NAME[r['family']]}.tgf"))
    out.sort(key=lambda s: FAMILIES.index(s.slot))
    km = by_id(read_csv(s04 / "kmin.csv"))[ds.id]
    out.append(Slot(ds.id, "OM", "reference", int(km["k"]), int(km["w_star"]), s04 / "models" / ds.id / "OM.tgf",
                    _optima(s04 / "optima" / ds.id / "kmin"), int(km["n_optima"]), as_bool(km["optima_complete"])))
    for r in knee_rows(ctx):              # no knee in a window: no slot of that knee model (s06 lists it)
        if r["dataset"] != ds.id:
            continue
        name = r["model"]
        out.append(Slot(ds.id, name, "reference", int(r["k"]), int(r["w_star"]),
                        s06 / "models" / ds.id / f"{name}.tgf", _optima(s06 / "optima" / ds.id / KNEE_MODELS[name][1]),
                        int(r["n_optima"]), as_bool(r["optima_complete"])))
    seen = set()
    for r in sorted(read_csv(s07 / "equal_budget.csv"), key=lambda r: int(r["k"])):
        if r["dataset"] != ds.id or int(r["k"]) in seen:
            continue
        k = int(r["k"])
        seen.add(k)
        out.append(Slot(ds.id, f"k{k}", "equal_budget", k, int(r["w_star"]), s07 / "models" / ds.id / f"k{k}.tgf",
                        _optima(s07 / "optima" / ds.id / f"k{k}"), int(r["n_optima"]), as_bool(r["optima_complete"])))
    return out


@dataclass
class SlotModels:
    """The distinct models of a dataset's slots: hash -> (model, file), and per slot its hashes."""
    models: dict
    files: dict
    slot_hashes: dict               # slot name -> [canonical hash, other optima hashes...]


def slot_models(slot_list: list[Slot], with_optima: bool) -> SlotModels:
    models, files, per_slot = {}, {}, {}
    for s in slot_list:
        hashes = []
        for path in (s.canonical, *(s.optima if with_optima else ())):
            m = load_model(path)
            h = model_hash(m)
            if h not in models:
                models[h], files[h] = m, path
            if h not in hashes:
                hashes.append(h)
        per_slot[s.slot] = hashes
    return SlotModels(models, files, per_slot)


def slot_rows(slot_list: list[Slot], sm: SlotModels, results: Path) -> list[dict]:
    return [{"dataset": s.dataset, "slot": s.slot, "kind": s.kind, "k": s.k, "W": s.W,
             "model_hash": sm.slot_hashes[s.slot][0], "n_optima": s.n_optima, "optima_complete": s.optima_complete,
             "n_models": len(sm.slot_hashes[s.slot]), "models": ";".join(sm.slot_hashes[s.slot]),
             "path": s.canonical.relative_to(results).as_posix()} for s in slot_list]


SLOT_COLUMNS = ["dataset", "slot", "kind", "k", "W", "model_hash", "n_optima", "optima_complete", "n_models", "models",
                "path"]


def read_slots(stage_dir: Path) -> list[dict]:
    """``slots.csv`` of s08_fitness, with ``models`` as a list of hashes."""
    rows = read_csv(stage_dir / "slots.csv")
    for r in rows:
        r["models"] = r["models"].split(";") if r["models"] else []
    return rows


# --- self-loops in the evaluated models --------------------------------------------------
SELF_LOOP_POLICIES = ("none", "restore")


def self_loop_policies(ctx) -> tuple[str, str]:
    """(setting of the article, the other one) of ``evaluation.self_loops``."""
    p = ctx.cfg.section("evaluation").get("self_loops", "none")
    if p not in SELF_LOOP_POLICIES:
        raise ValueError(f"evaluation.self_loops = {p!r}: one of {SELF_LOOP_POLICIES}")
    return p, next(q for q in SELF_LOOP_POLICIES if q != p)


def evaluated_model(model, full, policy: str):
    """The DFG that is evaluated for ``model``: with ``restore`` every self-loop of ``full`` added
    (self-loops never affect soundness, so all methods filter the DFG without them), with
    ``none`` the model as it is."""
    if policy == "none":
        return model
    if policy != "restore":
        raise ValueError(f"unknown self-loop policy {policy!r}")
    have = model.edge_keys()
    return model.with_edges((*model.edges, *(e for e in full.self_loops()
                                             if (e.from_vertex.name, e.to_vertex.name) not in have)))


# --- logs -------------------------------------------------------------------------------
def log_variants(ctx, ds) -> tuple[Counter, dict, str]:
    """(variants, report, variants hash) of a dataset's log, after the gate log ↔ full DFG (gate 2).

    The variants are cached in ``cache/variants/<id>.json`` with the SHA-256 of the log file
    and the lifecycle filter; a changed log or filter reads the file again.
    """
    log = ctx.cfg.log_path(ds)
    sha = ctx.file_sha(log)
    store = ctx.cache("variants") / f"{ds.id}.json"
    cached = json.loads(store.read_text(encoding="utf-8")) if store.exists() else None
    if cached and cached["log_sha256"] == sha and cached["lifecycle"] == ds.lifecycle:
        variants = Counter({tuple(v): int(c) for v, c in cached["variants"]})
        report = cached["report"]
    else:
        variants, rep = read_variants(log, keep_lifecycle=ds.lifecycle)
        report = rep.as_dict()
        report["path"] = ds.log
        tmp = store.with_suffix(".tmp")
        tmp.write_text(json.dumps({"log_sha256": sha, "lifecycle": ds.lifecycle, "report": report,
                                   "variants": [[list(v), c] for v, c in sorted(variants.items())]},
                                  ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, store)
    check_log_matches_dfg(variants, read_full(ctx, ds))
    return variants, dict(report, log_sha256=sha), variants_hash(variants)


def check_logs(ctx) -> list[dict]:
    """Every configured event log: present, read (variants cached), gate 2."""
    import time

    from ...quality import GateError

    rows = []
    for ds in ctx.cfg.evaluated():
        path = ctx.cfg.log_path(ds)
        if not path.exists():
            rows.append({"dataset": ds.id, "log": ds.log, "status": "missing"})
            ctx.report(f"{ds.id}: MISSING {ds.log}")
            continue
        t0 = time.perf_counter()
        try:
            variants, _, _ = log_variants(ctx, ds)
        except GateError as exc:
            rows.append({"dataset": ds.id, "log": ds.log, "status": "gate failed", "error": str(exc)})
            ctx.report(f"{ds.id}: FAIL {exc}")
            continue
        rows.append({"dataset": ds.id, "log": ds.log, "status": "ok", "traces": sum(variants.values()),
                     "variants": len(variants), "seconds": round(time.perf_counter() - t0, 1)})
        ctx.report(f"{ds.id}: ok ({sum(variants.values())} traces, {len(variants)} variants, "
                   f"{time.perf_counter() - t0:.0f} s)")
    return rows
