"""The illustrative example of the article, recomputed from its event log.

``tests/data/illustrative_example/``: the log (the one event log in the repository) and
``illustrative_example.json`` with every value shown in the text and the figure of the example.
The tests recompute them with ``dfgx`` from the log: the DFG; k_min, the frontier W*(k), both
knee windows and their knees (Kneedle); the five heuristics (also
under 200 random orders of the input); the optima at every budget of the figure (unique, or the
stored one among several); the fitness of every model; and P_ent when Entropia is installed
(``DFGX_ENTROPIA_DIR``, see ``tools/entropia/README.md``).
"""
from __future__ import annotations

import json
import os
import random
from fractions import Fraction

import pytest

from conftest import ILLUSTRATIVE, REPO_ROOT, pm4py_trace_fitness
from dfgx.exact.milp import ExactModel
from dfgx.frontier.knee import kneedle
from dfgx.heuristics import greedy, smf_dijkstra, smf_greedy, twe_graph, twe_greedy
from dfgx.io.tgf import model_hash, read_tgf
from dfgx.model import DFG
from dfgx.frontier import k_max, k_max_wide
from dfgx.quality.checks import check_log_matches_dfg, induced_edges
from dfgx.quality.fitness import alignment_fitness
from dfgx.quality.xes import read_variants

SRC, SNK = "|>", "[]"
EX = json.loads((ILLUSTRATIVE / "illustrative_example.json").read_text(encoding="utf-8"))
MODELS = [(h, x) for h, x in EX["heuristics"].items()] + [(f"OPT({x['k']})", x) for x in EX["optima"].values()]


def dfg_of(variants, rng=None) -> DFG:
    items = sorted((a, b, w) for (a, b), w in induced_edges(variants, SRC, SNK).items() if a != b)
    if rng:
        rng.shuffle(items)
    return DFG.from_tuples(items)


def edge_set(d) -> frozenset:
    return frozenset((e.from_vertex.name, e.to_vertex.name) for e in d.distinct_edges().edges)


def heuristics(d) -> dict:
    s = smf_dijkstra(d)
    return {"G": edge_set(greedy(d)), "TWE": edge_set(twe_graph(d)), "TWE+G": edge_set(twe_greedy(d)),
            "SMf": edge_set(s), "SMf+G": edge_set(smf_greedy(s))}


@pytest.fixture(scope="module")
def variants():
    return read_variants(ILLUSTRATIVE / "illustrative_example_log.xes")[0]


@pytest.fixture(scope="module")
def dfg(variants):
    return dfg_of(variants)


@pytest.fixture(scope="module")
def model(dfg):
    return ExactModel(dfg)


@pytest.fixture(scope="module")
def frontier(dfg, model):
    lex = model.kmin_lexico()
    W = {lex.k: lex.W}
    for k in range(lex.k + 1, len(dfg.edges) + 1):
        W[k] = model.fixed_k(k).W
    return lex.k, W


def as_dfg(dfg, edges) -> DFG:
    w = {(e.from_vertex.name, e.to_vertex.name): e.weight for e in dfg.edges}
    return DFG.from_tuples([(a, b, w[(a, b)]) for a, b in sorted(map(tuple, edges))])


def test_log_and_dfg(variants, dfg):
    assert sorted((" ".join(v), n) for v, n in variants.items()) == sorted((x["variant"], x["count"])
                                                                          for x in EX["log"])
    assert sorted((e.from_vertex.name, e.to_vertex.name, e.weight) for e in dfg.edges) == sorted(
        (e["from"], e["to"], e["weight"]) for e in EX["dfg_edges"])
    tgf, _ = read_tgf(ILLUSTRATIVE / "illustrative_example.tgf")      # the input of the pipeline (quick mode)
    check_log_matches_dfg(variants, tgf)
    assert model_hash(tgf) == model_hash(dfg)


def test_frontier_budgets_and_knee(dfg, frontier):
    kmin, W = frontier
    V, E = len(dfg.vertices), len(dfg.edges)
    kmx = k_max(V, kmin, E)
    knee = kneedle(list(range(kmin, kmx + 1)), [W[k] for k in range(kmin, kmx + 1)])
    assert (kmin, knee, kmx) == tuple(EX["budgets"][k] for k in ("k_min", "knee", "k_max"))
    kmx4 = k_max_wide(V, kmin, E)
    knee4 = kneedle(list(range(kmin, kmx4 + 1)), [W[k] for k in range(kmin, kmx4 + 1)])
    assert (knee4, kmx4) == (EX["budgets"]["knee4"], EX["budgets"]["k_max4"])
    assert {str(k): w for k, w in W.items()} == EX["frontier_full"]
    dist = {k: Fraction(W[k] - W[kmin], W[kmx] - W[kmin]) - Fraction(k - kmin, kmx - kmin)
            for k in range(kmin, kmx + 1)}
    assert {str(k): round(float(x), 9) for k, x in dist.items()} == {
        k: round(x, 9) for k, x in EX["kneedle"]["distance_above_chord"].items()}


def test_heuristics(variants, dfg):
    h = heuristics(dfg)
    for name, edges in h.items():
        assert sorted(map(list, edges)) == sorted(EX["heuristics"][name]["edges"]), name
    rng = random.Random(0)
    for _ in range(200):
        d = dfg_of(variants, rng)
        assert heuristics(DFG(rng.sample(list(d.vertices), len(d.vertices)), d.edges)) == h


def test_optima(model):
    for x in EX["optima"].values():
        found = model.enumerate_optima(x["k"], cap=4)
        sets = [sorted([e.from_vertex.name, e.to_vertex.name] for e in o) for o in found.optima]
        n = EX["n_optima"].get(str(x["k"]), 1)
        assert found.complete and len(sets) == n, x["k"]
        assert sorted(x["edges"]) in sets, x["k"]


@pytest.mark.parametrize("name, x", MODELS, ids=[m[0] for m in MODELS])
def test_fitness(variants, dfg, name, x):
    model = as_dfg(dfg, x["edges"])
    f = alignment_fitness(variants, model)
    assert round(float(f.trace_fitness_exact), 9) == round(x["fitness"], 9)
    assert f.trace_fitness == pytest.approx(pm4py_trace_fitness(variants, model), abs=1e-12)


@pytest.fixture(scope="module")
def entropia():
    from dfgx.quality.entropia.runner import EntropiaSetup, EntropiaSetupError
    if not os.environ.get("DFGX_ENTROPIA_DIR"):
        pytest.skip("Entropia not installed (set DFGX_ENTROPIA_DIR, see tools/entropia/README.md)")
    build = os.environ.get("DFGX_ENTROPIA_BUILD") or REPO_ROOT / "tools" / "entropia" / "build"
    try:
        return EntropiaSetup.locate(build_dir=build, xmx="2g")
    except EntropiaSetupError as exc:
        pytest.skip(f"Entropia not usable: {exc}")


@pytest.mark.parametrize("name, x", MODELS, ids=[m[0] for m in MODELS])
def test_precision(entropia, variants, dfg, tmp_path, name, x):
    from dfgx.quality.entropia.runner import precision
    r = precision(entropia, as_dfg(dfg, x["edges"]), variants, tmp_path, timeout=600)
    assert round(r["precision"], 9) == round(x["precision"], 9)
