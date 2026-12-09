"""Helpers shared by the stages: files, DFGs, models, CSV and JSON."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from ...io.tgf import read_tgf, write_tgf
from ...model import DFG

FAMILIES = ("G", "TWE", "TWE+G", "SMf", "SMf+G")
FILE_NAME = {"G": "G", "TWE": "TWE", "TWE+G": "TWE_G", "SMf": "SMf", "SMf+G": "SMf_G"}
REF1_DIR = {"G": "greedy", "TWE": "two-ways-edmonds", "TWE+G": "two-ways-edmonds-greedy",
            "SMf": "splitminer-filtering", "SMf+G": "splitminer-filtering-greedy"}


def ref1_model_path(dataset_id: str, family: str) -> str:
    return f"data/paper-results/dfg/{REF1_DIR[family]}/{dataset_id}.tgf"


def read_full(ctx, ds) -> DFG:
    dfg, _ = read_tgf(ctx.cfg.path(ds.dfg))
    return dfg


def distinct(dfg: DFG) -> DFG:
    """The DFG with every (source, target) pair once (TWE lists some edges twice)."""
    seen, edges = set(), []
    for e in dfg.edges:
        if (e.from_vertex, e.to_vertex) not in seen:
            seen.add((e.from_vertex, e.to_vertex))
            edges.append(e)
    return dfg.with_edges(edges)


def weight(dfg: DFG) -> int:
    return sum(e.weight for e in distinct(dfg).edges)


def save_model(dfg: DFG, path: Path) -> str:
    return write_tgf(distinct(dfg), path)


def load_model(path: Path) -> DFG:
    return read_tgf(path)[0]


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n", extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})
    os.replace(tmp, path)
    return path


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def as_bool(v) -> bool:
    return v is True or str(v).lower() == "true"


def by_id(rows: list[dict], key: str = "dataset") -> dict[str, dict]:
    return {r[key]: r for r in rows}


def configure(ctx) -> None:
    from ...exact import configure_solver

    s = ctx.cfg.section("solver")
    configure_solver(threads=int(s.get("threads", 1)), random_seed=int(s.get("random_seed", 0)))


def reported_row(ds_id: str, rep, **extra) -> dict:
    from ...io.tgf import model_hash
    return {"dataset": ds_id, "k": rep.k, "w_star": rep.W, "n_optima": rep.n_optima,
            "optima_complete": rep.optima_complete, "route": rep.route, "unique": rep.unique,
            "model_hash": model_hash(rep.as_dfg()), "seconds": round(rep.time_total, 3), **extra}


def save_optima(rep, folder: Path) -> int:
    """The enumerated optima (all of them if the enumeration finished) as ``<i>.tgf``."""
    for i, edges in enumerate(rep.enumeration.optima, start=1):
        save_model(DFG(rep.vertices, edges), folder / f"{i}.tgf")
    return len(rep.enumeration.optima)
