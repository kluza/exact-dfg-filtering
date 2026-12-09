"""Running the stages in order, skipping those whose manifest is current."""
from __future__ import annotations

import json
import os
import shutil
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..io.tgf import file_sha256
from . import manifest
from .config import Config
from .stages import ORDER, STAGES


class StageError(RuntimeError):
    pass


@dataclass
class Context:
    cfg: Config
    results: Path
    report: Callable[[str], None] = print
    _sha: dict | None = field(default=None, repr=False)

    def stage_dir(self, name: str) -> Path:
        return self.results / name

    def cache(self, *parts: str) -> Path:
        p = self.results.joinpath("cache", *parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def file_sha(self, path: Path) -> str | None:
        """SHA-256 of an input file; files of at least :data:`BIG` bytes (event logs, up to GBs) are
        remembered by (path, size, modification time) in ``cache/sha256.json``."""
        path = Path(path)
        if not path.exists():
            return None
        st = path.stat()
        if st.st_size < BIG:
            return file_sha256(path)
        store = self.results / "cache" / "sha256.json"
        if self._sha is None:
            self._sha = json.loads(store.read_text()) if store.exists() else {}
        key = str(path.resolve())
        rec = self._sha.get(key)
        if rec and rec["size"] == st.st_size and rec["mtime_ns"] == st.st_mtime_ns:
            return rec["sha256"]
        sha = file_sha256(path)
        self._sha[key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha}
        store.parent.mkdir(parents=True, exist_ok=True)
        tmp = store.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._sha, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, store)
        return sha


BIG = 16 * 2 ** 20


def default_results(cfg: Config) -> Path:
    return cfg.root / "results" / "pipeline" / cfg.mode


def closure(names) -> list[str]:
    """The stages ``names`` with all their dependencies, in pipeline order."""
    need: set[str] = set()

    def add(n):
        if n not in STAGES:
            raise KeyError(f"unknown stage {n!r}; stages: {', '.join(ORDER)}")
        if n not in need:
            need.add(n)
            for d in STAGES[n].DEPENDS:
                add(d)
    for n in names:
        add(n)
    return [n for n in ORDER if n in need]


def key_parts(ctx: Context, name: str) -> dict:
    mod = STAGES[name]
    deps = {}
    for d in mod.DEPENDS:
        m = manifest.read(ctx.stage_dir(d))
        if not m or m.get("status") != "ok":
            raise StageError(f"{name} needs {d}, which has not run")
        deps[d] = m["outputs_digest"]
    data = {}
    for p in mod.inputs(ctx):
        data[input_label(ctx, p)] = ctx.file_sha(p)
    parts = {"stage": name, "version": mod.VERSION, "code": manifest.code_hash(mod), "mode": ctx.cfg.mode,
             "datasets": ctx.cfg.datasets_hash(), "config": ctx.cfg.section_hash(*mod.CONFIG), "depends": deps,
             "data": data}
    if hasattr(mod, "key_extra"):            # e.g. the identity of the Entropia installation
        parts["extra"] = mod.key_extra(ctx)
    return parts


def input_label(ctx: Context, path: Path) -> str:
    """The name of an input file in a stage key: ``event_logs/<file>`` for an event log, wherever
    the event-log folder is; otherwise the path relative to the repository root."""
    path = Path(path)
    if path.is_relative_to(ctx.cfg.logs_dir):
        return "event_logs/" + path.relative_to(ctx.cfg.logs_dir).as_posix()
    if path.is_relative_to(ctx.cfg.root):
        return path.relative_to(ctx.cfg.root).as_posix()
    return str(path)


def duration(seconds: float) -> str:
    """``12.3 s`` below two minutes, else ``29 min 32 s``."""
    if seconds < 120:
        return f"{seconds:.1f} s"
    m, s = divmod(round(seconds), 60)
    return f"{m} min {s} s"


def run(cfg: Config, stages=None, *, results: Path | None = None, force=False,
        report: Callable[[str], None] = print) -> dict[str, str]:
    """Run ``stages`` (default: all) and their dependencies; returns stage -> "ran"/"current"."""
    ctx = Context(cfg, Path(results) if results else default_results(cfg), report)
    ctx.results.mkdir(parents=True, exist_ok=True)
    todo = closure(stages or ORDER)
    forced = set(todo) if force is True else set(force or ())
    status = {}
    report(f"{len(todo)} stages: {', '.join(todo)}")
    for i, name in enumerate(todo, 1):
        step = f"({i}/{len(todo)})"
        parts = key_parts(ctx, name)
        key = manifest.stage_key(parts)
        d = ctx.stage_dir(name)
        if name not in forced and manifest.is_current(d, key):
            status[name] = "current"
            report(f"[{name}] current {step}")
            continue
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        report(f"[{name}] running {step}")
        t0, started = time.perf_counter(), manifest.now()
        record = {"stage": name, "key": key, "key_parts": parts, "overrides": cfg.overrides, "started": started,
                  "versions": manifest.versions(), "machine": manifest.machine(), "git": manifest.git_info(cfg.root)}
        try:
            summary = STAGES[name].run(ctx, d) or {}
        except Exception as exc:
            manifest.write(d, dict(record, status="failed", error=f"{type(exc).__name__}: {exc}",
                                   traceback=traceback.format_exc(), seconds=time.perf_counter() - t0))
            raise StageError(f"{name} failed: {exc}") from exc
        manifest.write(d, dict(record, status="ok", summary=summary, finished=manifest.now(),
                               seconds=round(time.perf_counter() - t0, 3)))
        status[name] = "ran"
        report(f"[{name}] done in {duration(time.perf_counter() - t0)} {step}")
    return status


def stage_status(cfg: Config, results: Path | None = None) -> dict[str, str]:
    """For every stage: "current", "stale", "failed" or "missing" (without running anything).

    A stage is "stale" also when a stage it depends on is not current: ``run`` would rerun that
    stage first, and its new outputs change the keys of the stages after it.
    """
    ctx = Context(cfg, Path(results) if results else default_results(cfg), lambda m: None)
    out = {}
    for name in ORDER:
        m = manifest.read(ctx.stage_dir(name))
        if m is None:
            out[name] = "missing"
            continue
        if m.get("status") != "ok":
            out[name] = "failed"
            continue
        if any(out[d] != "current" for d in STAGES[name].DEPENDS):
            out[name] = "stale"
            continue
        try:
            key = manifest.stage_key(key_parts(ctx, name))
        except StageError:
            out[name] = "stale"
            continue
        out[name] = "current" if manifest.is_current(ctx.stage_dir(name), key) else "stale"
    return out
