"""Golden facts of the input DFGs and heuristic models of Chapela-Campa et al. [1].

The values in data/*.csv pin the files of [1] (SHA-256) and the facts derived from them.
Provenance and independent cross-checks: data/README.md.
"""
import csv
from pathlib import Path

import pytest

from dfgx.io.tgf import canonical_tgf, file_sha256, model_hash, parse_tgf, read_tgf
from dfgx.soundness import is_sound, is_spanning_subgraph, terminals

DATA = Path(__file__).parent / "data"
REPO = Path(__file__).resolve().parents[2]


def _rows(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


FACTS = _rows("ref1_dfg_facts.csv")
MODELS = _rows("ref1_heuristic_models.csv")
REAL = [r for r in FACTS if r["file"].startswith("data/dfgs/real-life/")]


def test_golden_sets_are_complete():
    assert len(REAL) == 13 and len(FACTS) == 15
    assert len(MODELS) == 65
    assert {r["algorithm"] for r in MODELS} == {"greedy", "splitminer-filtering", "splitminer-filtering-greedy",
                                                "two-ways-edmonds", "two-ways-edmonds-greedy"}


@pytest.mark.parametrize("row", FACTS, ids=[r["dataset"] for r in FACTS])
def test_input_dfg_facts(row):
    path = REPO / row["file"]
    assert file_sha256(path) == row["file_sha256"], "input file of [1] changed"
    dfg, rep = read_tgf(path)
    noloop = dfg.without_self_loops()
    source, sink = terminals(noloop)
    got = dict(
        n_vertices=dfg.vertex_count, n_activities=dfg.vertex_count - 2,
        n_edges_with_loops=dfg.edge_count, n_self_loops=rep.n_self_loops, n_edges=noloop.edge_count,
        w_full_with_loops=dfg.total_weight(), w_full=noloop.total_weight(),
        w_self_loops=dfg.total_weight() - noloop.total_weight(),
        n_duplicate_lines=rep.n_duplicate_lines, n_edge_lines=rep.n_edge_lines)
    assert got == {k: int(row[k]) for k in got}
    assert (source.name, sink.name) == (row["source"], row["sink"])
    assert is_sound(noloop) and row["sound"] == "True"
    assert model_hash(dfg) == row["model_hash"]
    assert model_hash(noloop) == row["model_hash_noloop"]


@pytest.mark.parametrize("row", REAL, ids=[r["dataset"] for r in REAL])
def test_canonical_round_trip_of_ref1_dfgs(row):
    dfg, _ = read_tgf(REPO / row["file"])
    again, rep = parse_tgf(canonical_tgf(dfg))
    assert again.same_graph(dfg) and rep.n_duplicate_lines == 0
    assert [e for e in again.edges] == [e for e in dfg.edges]   # same edge order after reading


@pytest.mark.parametrize("row", MODELS, ids=[f"{r['algorithm']}-{r['dataset']}" for r in MODELS])
def test_ref1_heuristic_models(row):
    path = REPO / "data/paper-results/dfg" / row["algorithm"] / f"{row['dataset']}.tgf"
    assert file_sha256(path) == row["file_sha256"], "model file of [1] changed"
    model, rep = read_tgf(path)
    full, _ = read_tgf(REPO / f"data/dfgs/real-life/{row['dataset']}-full.tgf")
    got = dict(n_edge_lines=rep.n_edge_lines, n_duplicate_lines=rep.n_duplicate_lines,
               n_edges=model.edge_count, n_self_loops=rep.n_self_loops, weight=model.total_weight())
    assert got == {k: int(row[k]) for k in got}
    assert is_sound(model, "|>", "[]")
    assert is_spanning_subgraph(model, full)
    assert model_hash(model) == row["model_hash"]


def test_only_two_ways_edmonds_files_repeat_lines():
    with_repeats = {r["algorithm"] for r in MODELS if int(r["n_duplicate_lines"]) > 0}
    assert with_repeats == {"two-ways-edmonds"}
    ccc = next(r for r in MODELS if r["algorithm"] == "two-ways-edmonds"
               and r["dataset"] == "Conformance-Checking-Challenge-2019")
    assert int(ccc["n_duplicate_lines"]) == 25
