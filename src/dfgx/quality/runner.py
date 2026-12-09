"""Running a quality metric as a stage step: subprocess, time limit, result cache.

Each fitness computation runs in a fresh Python subprocess with an explicit environment
(``PYTHONHASHSEED=0`` and one thread for the numerical libraries) and a time limit; the
pm4py version is recorded. Results are appended to a JSON-lines file, one row per
computation, keyed by (SHA-256 of the canonical TGF of the model, SHA-256 of the
variants, metric version, pm4py version). A stage builds its *current* view from the list
of its current models (:func:`current_view`), never from "the newest row".
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

from ..io.tgf import canonical_tgf, model_hash, read_tgf
from ..model import DFG
from .checks import check_log_matches_dfg, check_model
from .fitness import METRIC_VERSION
from .xes import Variants, XesReport, read_variants, variants_hash

ENVIRONMENT = {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}


def pm4py_version() -> str:
    return version("pm4py")


def cache_key(model: DFG, log_hash: str) -> dict:
    return {"model_hash": model_hash(model), "log_hash": log_hash, "metric_version": METRIC_VERSION,
            "pm4py_version": pm4py_version()}


def read_rows(path: str | os.PathLike) -> list[dict]:
    """All rows of a results file; a damaged line is an error, not a skipped row."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {no}: damaged row ({exc})") from None
    return rows


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _matches(row: dict, key: dict) -> bool:
    return all(row.get(k) == v for k, v in key.items())


def lookup(rows: list[dict], key: dict, timeout: float | None) -> dict | None:
    """The newest successful row for ``key``; else a time limit reached with at least the same
    limit, which a new run would only repeat. An error is never reused: it may be transient
    (memory, an interrupted process), so the next run computes the model again."""
    hits = [r for r in rows if _matches(r, key)]
    ok = [r for r in hits if r["status"] == "ok"]
    if ok:
        return ok[-1]
    for r in reversed(hits):
        if r["status"] == "timeout" and timeout is not None and r.get("timeout_s", 0) >= timeout:
            return r
    return None


def compute_in_subprocess(model: DFG, variants: Variants, timeout: float | None) -> dict:
    """Fitness in a fresh interpreter; returns a row body with ``status`` ok, timeout or error."""
    with tempfile.TemporaryDirectory(prefix="dfgx-fitness-") as tmp:
        inp, out = Path(tmp) / "input.json", Path(tmp) / "output.json"
        inp.write_text(json.dumps({"model_tgf": canonical_tgf(model),
                                   "variants": [[list(v), c] for v, c in sorted(variants.items())]},
                                  ensure_ascii=False), encoding="utf-8")
        env = dict(os.environ, **ENVIRONMENT)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run([sys.executable, "-m", "dfgx.quality.worker", str(inp), str(out)], env=env,
                                  capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "wall_s": time.perf_counter() - t0}
        if proc.returncode != 0 or not out.exists():
            tail = (proc.stderr or "").strip().splitlines()[-3:]
            return {"status": "error", "error": " | ".join(tail) or f"exit code {proc.returncode}",
                    "wall_s": time.perf_counter() - t0}
        body = json.loads(out.read_text(encoding="utf-8"))
        body.update(status="ok", wall_s=time.perf_counter() - t0)
        return body


def _row(key: dict, body: dict, labels: dict | None, timeout: float | None) -> dict:
    row = dict(key, **body, labels=labels or {}, timeout_s=timeout,
               timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    if body["status"] == "ok" and body.get("pm4py_version") != key["pm4py_version"]:
        row.update(status="error", error=f"pm4py {body.get('pm4py_version')} in the subprocess, "
                                         f"{key['pm4py_version']} expected")
    return row


def run_fitness(model: DFG, variants: Variants, *, log_hash: str | None = None, cache: str | os.PathLike | None = None,
                timeout: float | None = 3600.0, labels: dict | None = None, force: bool = False) -> dict:
    """Fitness row for ``model`` (cached if ``cache`` is given); ``labels`` are stored with the row."""
    return run_fitness_many([(labels or {}, model)], variants, log_hash=log_hash, cache=cache, timeout=timeout,
                            force=force)[0]


def run_fitness_many(models: list[tuple[dict, DFG]], variants: Variants, *, log_hash: str | None = None,
                     cache: str | os.PathLike | None = None, timeout: float | None = 3600.0, workers: int = 1,
                     force: bool = False, report=None) -> list[dict]:
    """Fitness rows for several models of one log, in the order given.

    Cached rows are reused (:func:`lookup`); the others are computed in up to ``workers``
    subprocesses at a time, and each new row is appended to the cache as soon as it is done,
    so an interrupted run resumes where it stopped. ``report(done, total, row)`` is called
    after every new row.
    """
    log_hash = log_hash or variants_hash(variants)
    path = Path(cache) if cache is not None else None
    rows = read_rows(path) if path is not None and not force else []
    out: list[dict | None] = [None] * len(models)
    todo = []
    for i, (labels, model) in enumerate(models):
        key = cache_key(model, log_hash)
        hit = lookup(rows, key, timeout) if path is not None and not force else None
        if hit is not None:
            out[i] = dict(hit, cached=True)
        else:
            todo.append((i, labels, model, key))
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futures = {ex.submit(compute_in_subprocess, m, variants, timeout): (i, lab, key) for i, lab, m, key in todo}
        for n, fut in enumerate(as_completed(futures), start=1):
            i, labels, key = futures[fut]
            row = _row(key, fut.result(), labels, timeout)
            if path is not None:
                _append(path, row)
            out[i] = dict(row, cached=False)
            if report is not None:
                report(n, len(todo), out[i])
    return out


def current_view(rows: list[dict], models: list[tuple[dict, DFG]], log_hash: str) -> list[dict | None]:
    """For each current model (labels, model) its successful cached row, or None."""
    out = []
    for _, model in models:
        key = cache_key(model, log_hash)
        ok = [r for r in rows if _matches(r, key) and r["status"] == "ok"]
        out.append(ok[-1] if ok else None)
    return out


def load_log(log_path: str | os.PathLike, full_tgf: str | os.PathLike,
             keep_lifecycle: str | None = None) -> tuple[Variants, XesReport, DFG, str]:
    """Variants of a log after the log-DFG gate: (variants, report, full DFG, variants hash)."""
    variants, report = read_variants(log_path, keep_lifecycle=keep_lifecycle)
    full, _ = read_tgf(full_tgf)
    check_log_matches_dfg(variants, full)
    return variants, report, full, variants_hash(variants)


def evaluate(models: list[tuple[dict, DFG]], variants: Variants, full: DFG, log_hash: str, *,
             cache: str | os.PathLike | None = None, timeout: float | None = 3600.0) -> list[dict]:
    """Fitness rows for several models of one log; every model passes the model gate first."""
    for labels, model in models:
        try:
            check_model(model, full)
        except ValueError as exc:
            raise type(exc)(f"{labels}: {exc}") from None
    return run_fitness_many(models, variants, log_hash=log_hash, cache=cache, timeout=timeout)
