"""s09_entropia: entropy-based precision P_ent (Entropia 1.7, dense eigenvalue patch v3).

The models are those of s08_fitness (``slots.csv``, ``models.csv``) on the logs listed in
``entropia.datasets`` (default: the seven logs for which [1] reports precision), with the
alternative optima when ``entropia.optima`` is true, each with both settings of
``evaluation.self_loops`` as in s08_fitness (``precision.csv``: the setting of the article,
``precision_alt.csv``: the other one). Each distinct evaluated model runs once per log,
cached in ``cache/entropia/<id>.jsonl`` by model, variants, PNML translation, patch jar,
jbpt commit, Entropia jar, maxn, skips and measure; ``execution.entropia_workers`` Java
processes run at once. Values: ``ok`` gives the precision, ``empty_intersection`` gives 0
(no log trace matches the model within the skips), ``too_large`` and ``timeout`` give "---";
``error`` and ``eig_failed`` also give "---" and are reported by verify. ``check_failed`` and
``invalid`` (inconsistent output) stop the stage.

Entropia is found in the folder named by ``DFGX_ENTROPIA_DIR`` (see
``tools/entropia/README.md``), the built patch in ``tools/entropia/build``, Java in ``DFGX_JAVA``
or on the PATH. ``entropia.enabled = false`` (e.g. ``--set entropia.enabled=false`` for a run
without Entropia) or an installation that cannot be found writes no values and says why in
``setup.json``; the installation (jar hashes, jbpt commit, Java version) is part of the key,
so a stage run without it is stale once it is installed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from functools import cache

from ...io.tgf import read_tgf
from ...quality.entropia import EntropiaSetup, EntropiaSetupError, precision_many
from ...quality.entropia import write_csv as write_entropia_csv
from ...quality.entropia.runner import DEFAULT_XMX
from .common import read_csv, read_full, write_json
from .slots import evaluated_model, log_variants, read_slots, self_loop_policies

NAME = "s09_entropia"
DEPENDS = ("s08_fitness",)
CONFIG = ("entropia", "evaluation")
VERSION = 1
BUILD_DIR = "tools/entropia/build"
FATAL = ("check_failed", "invalid")
LABELS = ("dataset", "model_hash")
FILES = ("precision.csv", "precision_alt.csv")       # setting of the article, the other one


def selected(ctx):
    sel = ctx.cfg.section("entropia").get("datasets", "all")
    return [ds for ds in ctx.cfg.evaluated() if sel == "all" or ds.id in set(sel)]


def inputs(ctx):
    return []


@cache
def _java_version(java: str) -> str:
    try:
        p = subprocess.run([java, "-version"], capture_output=True, text=True, timeout=60, check=False)
        return (p.stderr or p.stdout).strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError) as exc:
        return f"unknown ({exc})"


def locate(ctx) -> tuple[EntropiaSetup | None, str | None]:
    e = ctx.cfg.section("entropia")
    if not e.get("enabled", True):
        return None, "disabled (entropia.enabled = false)"
    folder = os.environ.get("DFGX_ENTROPIA_DIR")
    if not folder:
        return None, "unavailable: DFGX_ENTROPIA_DIR is not set (see tools/entropia/README.md)"
    try:
        setup = EntropiaSetup.locate(entropia_dir=folder, build_dir=ctx.cfg.path(BUILD_DIR),
                                     java=os.environ.get("DFGX_JAVA") or shutil.which("java"),
                                     xmx=str(e.get("xmx", DEFAULT_XMX)))
    except (EntropiaSetupError, OSError, KeyError) as exc:
        return None, f"unavailable: {exc}"
    return setup, None


def identity(setup: EntropiaSetup | None, reason: str | None) -> dict:
    if setup is None:
        return {"available": False, "reason": reason}
    b = setup.build_info
    return {"available": True, "dense_jar_sha256": b["jar_sha256"], "jbpt_commit": b["jbpt_commit"],
            "entropia_files_sha256": b["entropia_files_sha256"], "patch_version": b.get("patch_version"),
            "java": _java_version(setup.java), "xmx": setup.xmx}


def key_extra(ctx) -> dict:
    return identity(*locate(ctx))


def run(ctx, out):
    e = ctx.cfg.section("entropia")
    setup, reason = locate(ctx)
    info = {"enabled": bool(e.get("enabled", True)), **identity(setup, reason),
            "datasets": [ds.id for ds in selected(ctx)], "skips": int(e.get("skips", 3)),
            "maxn": int(e.get("maxn", 6000)), "timeout": float(e.get("timeout", 14400.0)),
            "optima": bool(e.get("optima", True))}
    policies = self_loop_policies(ctx)
    info["self_loops"] = policies[0]
    write_json(out / "setup.json", info)
    rows = {p: [] for p in policies}
    if setup is None:
        ctx.report(f"  Entropia {reason}")
        for p, name in zip(policies, FILES):
            write_entropia_csv(rows[p], out / name, LABELS)
        return {"available": False, "reason": reason, "models": 0}
    workers = int(ctx.cfg.section("execution").get("entropia_workers", 1))
    s08 = ctx.stage_dir("s08_fitness")
    slots = read_slots(s08)
    paths = {(r["dataset"], r["model_hash"]): r["path"] for r in read_csv(s08 / "models.csv")}
    for ds in selected(ctx):
        mine = [s for s in slots if s["dataset"] == ds.id]
        if not mine:
            continue
        hashes = []
        for s in mine:                                  # canonical models first, then the other optima
            for h in s["models"][:1]:
                if h not in hashes:
                    hashes.append(h)
        if info["optima"]:
            for s in mine:
                for h in s["models"][1:]:
                    if h not in hashes:
                        hashes.append(h)
        variants, _, vhash = log_variants(ctx, ds)
        full = read_full(ctx, ds)
        filtered = {h: read_tgf(ctx.results / paths[ds.id, h])[0] for h in hashes}
        for policy in policies:
            models = [({"dataset": ds.id, "model_hash": h}, evaluated_model(filtered[h], full, policy)) for h in hashes]

            def progress(n, total, row, ds_id=ds.id, policy=policy):
                ctx.report(f"    {ds_id} ({policy}): {n}/{total} {row['status']} {row.get('precision', '')}")
            res = precision_many(setup, models, variants, ctx.cache("entropia_work"),
                                 cache=ctx.cache("entropia") / f"{ds.id}.jsonl", log_hash=vhash, skips=info["skips"],
                                 maxn=info["maxn"], timeout=info["timeout"], workers=workers, report=progress)
            rows[policy] += [dict(r, labels={"dataset": ds.id, "model_hash": h}) for h, r in zip(hashes, res)]
            ctx.report(f"  {ds.id} ({policy}): {len(res)} models, " + ", ".join(
                f"{st} {sum(r['status'] == st for r in res)}" for st in sorted({r["status"] for r in res})))
    for p, name in zip(policies, FILES):
        write_entropia_csv(rows[p], out / name, LABELS)
    bad = [f"{r['labels']['dataset']} {r['labels']['model_hash'][:12]}: {r['status']} {r.get('detail', '')}"
           for p in policies for r in rows[p] if r["status"] in FATAL]
    if bad:
        raise RuntimeError(f"{len(bad)} Entropia results are inconsistent: " + "; ".join(bad[:5]))
    counts = {}
    for p in policies:
        for r in rows[p]:
            counts.setdefault(p, {})[r["status"]] = counts.get(p, {}).get(r["status"], 0) + 1
    return {"available": True, "self_loops": policies[0], "models": len(rows[policies[0]]), "statuses": counts,
            "workers": workers}
