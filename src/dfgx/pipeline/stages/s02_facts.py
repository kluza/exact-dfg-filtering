"""s02: facts of the full DFGs of [1] (the dataset table)."""
from __future__ import annotations

from ...io.tgf import model_hash, read_tgf
from ...soundness import is_sound
from .common import write_csv

NAME = "s02_facts"
DEPENDS = ("s01_data",)
CONFIG = ()
VERSION = 1
COLUMNS = ["dataset", "group", "n_activities", "n_vertices", "n_edges_with_loops", "n_self_loops", "n_edges",
           "w_full_with_loops", "w_full", "model_hash_noloop", "sound"]


def inputs(ctx):
    return [ctx.cfg.path(ds.dfg) for ds in ctx.cfg.datasets]


def run(ctx, out):
    rows = []
    for ds in ctx.cfg.datasets:
        dfg, rep = read_tgf(ctx.cfg.path(ds.dfg))
        noloop = dfg.without_self_loops()
        rows.append({"dataset": ds.id, "group": ds.group, "n_activities": dfg.vertex_count - 2,
                     "n_vertices": dfg.vertex_count, "n_edges_with_loops": dfg.edge_count,
                     "n_self_loops": rep.n_self_loops, "n_edges": noloop.edge_count,
                     "w_full_with_loops": dfg.total_weight(), "w_full": noloop.total_weight(),
                     "model_hash_noloop": model_hash(noloop), "sound": is_sound(noloop)})
        if not rows[-1]["sound"]:
            raise ValueError(f"{ds.id}: the DFG without self-loops is not sound")
    write_csv(out / "facts.csv", rows, COLUMNS)
    return {"datasets": len(rows)}
