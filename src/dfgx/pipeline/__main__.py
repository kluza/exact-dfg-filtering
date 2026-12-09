"""Command line: ``python -m dfgx.pipeline run|status|logs [--mode quick|full] [--stages ...]``.

``logs`` reads every configured event log (the trace variants are cached for the run) and
checks that it induces exactly its full DFG of [1] (gate 2), without running any stage.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .config import MODES, ConfigError, load, parse_overrides
from .run import Context, StageError, default_results, run, stage_status
from .stages import ORDER


def report(message: str) -> None:
    """Progress line with the time of day, flushed at once (also when the output goes to ``tee``)."""
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dfgx.pipeline", description="Pipeline of the article.")
    ap.add_argument("command", choices=["run", "status", "logs"])
    ap.add_argument("--mode", choices=MODES, default="quick")
    ap.add_argument("--stages", default="", help=f"comma-separated, default all: {','.join(ORDER)}")
    ap.add_argument("--force", default="", help="stages to rerun even if current ('all' for every stage)")
    ap.add_argument("--root", default=".", help="repository root (with config/ and data/)")
    ap.add_argument("--results", default=None, help="results folder (default results/pipeline/<mode>)")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override a parameter of config/experiment.toml (TOML value), e.g. entropia.enabled=false")
    a = ap.parse_args(argv)
    try:
        cfg = load(Path(a.root), a.mode, overrides=parse_overrides(a.set))
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    results = Path(a.results) if a.results else None
    if a.command == "status":
        for name, st in stage_status(cfg, results).items():
            print(f"{name:20s} {st}")
        return 0
    if a.command == "logs":
        from .stages.slots import check_logs

        rows = check_logs(Context(cfg, results or default_results(cfg), report))
        bad = [r["dataset"] for r in rows if r["status"] != "ok"]
        print(f"{len(rows) - len(bad)} of {len(rows)} logs ok" + (f"; not ok: {', '.join(bad)}" if bad else ""))
        return 1 if bad else 0
    stages = [s for s in a.stages.split(",") if s] or None
    force = True if a.force == "all" else [s for s in a.force.split(",") if s]
    try:
        run(cfg, stages, results=results, force=force, report=report)
    except StageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
