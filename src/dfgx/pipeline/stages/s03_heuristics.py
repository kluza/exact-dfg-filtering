"""s03: the five heuristics of [1] (G, TWE, TWE+G, SMf, SMf+G) on every dataset.

G, TWE and TWE+G come from our ports of the code of [1]; SMf is the published model of [1]
(``smf = "published"``) or our SMf for the examples (``"ours"``); SMf+G is our Greedy on it.
For the real logs every model is compared with the published file of [1] (set of edges with
weights); the edge sequences are checked by the regression tests.
"""
from __future__ import annotations

from ...heuristics import greedy, smf_dijkstra, smf_greedy, smf_published, twe_graph, twe_greedy
from ...io.tgf import edge_multiset, model_hash, read_tgf
from ...soundness import is_sound, is_spanning_subgraph
from .common import FAMILIES, FILE_NAME, distinct, read_full, ref1_model_path, save_model, weight, write_csv

NAME = "s03_heuristics"
DEPENDS = ("s01_data",)
CONFIG = ()
VERSION = 1
COLUMNS = ["dataset", "family", "k", "W", "model_hash", "sound", "spanning", "ref1_identical"]


def inputs(ctx):
    paths = []
    for ds in ctx.cfg.datasets:
        paths.append(ctx.cfg.path(ds.dfg))
        if ds.group == "real":
            paths += [ctx.cfg.path(ref1_model_path(ds.id, f)) for f in FAMILIES]
    return paths


def models(ctx, ds) -> dict:
    full = read_full(ctx, ds)
    smf = (smf_published(ctx.cfg.path(ref1_model_path(ds.id, "SMf")), full) if ds.smf == "published"
           else smf_dijkstra(full))
    return {"G": greedy(full), "TWE": twe_graph(full), "TWE+G": twe_greedy(full), "SMf": smf, "SMf+G": smf_greedy(smf)}


def run(ctx, out):
    rows, differ = [], []
    for ds in ctx.cfg.datasets:
        full = read_full(ctx, ds).without_self_loops()
        for fam, m in models(ctx, ds).items():
            m = distinct(m)
            save_model(m, out / "models" / ds.id / f"{FILE_NAME[fam]}.tgf")
            same = None
            if ds.group == "real":
                ref, _ = read_tgf(ctx.cfg.path(ref1_model_path(ds.id, fam)))
                same = set(edge_multiset(m.edges)) == set(edge_multiset(ref.edges))
                if not same:
                    differ.append(f"{ds.id}/{fam}")
            rows.append({"dataset": ds.id, "family": fam, "k": m.edge_count, "W": weight(m), "model_hash": model_hash(m),
                         "sound": is_sound(m), "spanning": is_spanning_subgraph(m, full), "ref1_identical": same})
            if not (rows[-1]["sound"] and rows[-1]["spanning"]):
                raise ValueError(f"{ds.id} {fam}: not a sound spanning sub-DFG")
    write_csv(out / "heuristics.csv", rows, COLUMNS)
    return {"models": len(rows), "differ_from_ref1": differ}
