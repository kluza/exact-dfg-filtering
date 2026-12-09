"""s01: the input files of [1] against their pinned SHA-256.

The illustrative example (group ``example``) is not a file of [1]: its DFG is recorded with its
SHA-256 but not pinned (stage s08 checks that its log induces it)."""
from __future__ import annotations

from ...io.tgf import file_sha256
from .common import FAMILIES, ref1_model_path, write_json

NAME = "s01_data"
DEPENDS = ()
CONFIG = ()
VERSION = 1


def files(ctx, ds) -> list[str]:
    out = [ds.dfg]
    if ds.group == "real":
        out += [ref1_model_path(ds.id, f) for f in FAMILIES if ds.smf == "published" or not f.startswith("SMf")]
    return out


def inputs(ctx):
    paths = [ctx.cfg.path("config/checksums.sha256")]
    for ds in ctx.cfg.datasets:
        paths += [ctx.cfg.path(f) for f in files(ctx, ds)]
    return paths


def run(ctx, out):
    report, bad = {}, []
    for ds in ctx.cfg.datasets:
        checked = {}
        for rel in files(ctx, ds):
            p = ctx.cfg.path(rel)
            if not p.exists():
                bad.append(f"{rel}: missing")
                continue
            sha, want = file_sha256(p), ctx.cfg.checksums.get(rel)
            if ds.group == "example":
                pass
            elif want is None:
                bad.append(f"{rel}: not in config/checksums.sha256")
            elif sha != want:
                bad.append(f"{rel}: SHA-256 {sha} differs from the pinned {want}")
            checked[rel] = sha
        report[ds.id] = {"files": checked, "log": ds.log}
    if bad:
        raise ValueError("input files of [1] do not match: " + "; ".join(bad))
    write_json(out / "data.json", report)
    absent = [ds.log for ds in ctx.cfg.datasets if ds.log and not ctx.cfg.log_path(ds).exists()]
    if absent:
        ctx.report(f"  event logs not found (no fitness or precision for them): {', '.join(absent)}")
    return {"datasets": len(report)}
