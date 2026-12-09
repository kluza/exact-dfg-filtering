import math
import random
from collections import deque

import networkx as nx
import pytest

from dfgx.heuristics import (greedy, greedy_edges, smf_dijkstra, spanning_arborescence, twe_edge_list,
                             twe_graph, twe_greedy, widest_path_capacities)
from dfgx.model import DFG, Edge, Vertex
from dfgx.soundness import is_sound


def triples(edges):
    return [(e.from_vertex.name, e.to_vertex.name, e.weight) for e in edges]


def random_sound_dfg(rng, n_act, p, max_w=6, loops=False):
    """Start s, activities a0.., end t; a chain s->a0->...->t makes it sound; extra random edges."""
    acts = [f"a{i}" for i in range(n_act)]
    names = ["s", *acts, "t"]
    pairs = {(names[i], names[i + 1]) for i in range(len(names) - 1)}
    for u in ["s", *acts]:
        for v in [*acts, "t"]:
            if (u != v or loops) and rng.random() < p:
                pairs.add((u, v))
    pairs = sorted(pairs)
    rng.shuffle(pairs)
    return DFG.from_tuples([(u, v, rng.randint(1, max_w)) for u, v in pairs], vertices=names)


# --- Greedy ------------------------------------------------------------------------------

def kotlin_greedy(vertices, edges, source, sink):
    """Literal transcription of Greedy.kt (full reachability check on a copied list)."""
    def all_reached(es, start, forward):
        adj = {}
        for e in es:
            a, b = (e.from_vertex, e.to_vertex) if forward else (e.to_vertex, e.from_vertex)
            adj.setdefault(a, []).append(b)
        seen, q = set(), deque([start])
        while q:
            for w in adj.get(q.popleft(), []):
                if w not in seen:
                    seen.add(w)
                    q.append(w)
        return seen == set(vertices) - {start}

    cur = list(edges)
    for edge in sorted(edges, key=lambda e: e.weight):
        if (sum(e.from_vertex == edge.from_vertex for e in cur) > 1
                and sum(e.to_vertex == edge.to_vertex for e in cur) > 1):
            cand = list(cur)
            cand.remove(edge)
            if all_reached(cand, source, True) and all_reached(cand, sink, False):
                cur = cand
    return cur


@pytest.mark.parametrize("seed", range(40))
def test_greedy_matches_literal_kotlin_transcription(seed):
    rng = random.Random(seed)
    g = random_sound_dfg(rng, rng.randint(2, 9), rng.uniform(0.15, 0.6), max_w=rng.choice([2, 4, 10]))
    edges = list(g.edges)
    if seed % 2:                                      # list with copies, as in TWE+G
        edges = edges + [e for e in edges if rng.random() < 0.4]
    s, t = g.vertex("s"), g.vertex("t")
    ours = greedy_edges(list(g.vertices), edges, s, t)
    assert ours == kotlin_greedy(list(g.vertices), edges, s, t)


@pytest.mark.parametrize("seed", range(20))
def test_greedy_result_is_sound_and_inclusion_minimal(seed):
    rng = random.Random(100 + seed)
    g = random_sound_dfg(rng, rng.randint(2, 9), 0.4, loops=True)
    res = greedy(g)
    assert is_sound(res) and set(res.edges) <= set(g.edges) and not res.self_loops()
    for e in res.edges:                               # no edge can be dropped any more
        assert not is_sound(res.with_edges(x for x in res.edges if x != e))


def test_greedy_ties_follow_input_order():
    # s->a and s->b have the same weight; only one can go (a->b, b->a keep both reachable)
    base = [("s", "a", 1), ("s", "b", 1), ("a", "b", 5), ("b", "a", 5), ("a", "t", 9), ("b", "t", 9)]
    first = greedy(DFG.from_tuples(base))
    second = greedy(DFG.from_tuples([base[1], base[0], *base[2:]]))
    assert ("s", "a", 1) not in triples(first.edges) and ("s", "b", 1) in triples(first.edges)
    assert ("s", "b", 1) not in triples(second.edges) and ("s", "a", 1) in triples(second.edges)


def test_greedy_removes_first_copy_only():
    s, a, t = Vertex("s"), Vertex("a"), Vertex("t")
    e1, e2 = Edge(s, a, 3), Edge(a, t, 3)
    out = greedy_edges([s, a, t], [e1, e2, e1], s, t)
    assert out == [e2, e1]                             # first copy of s->a removed, second kept


def test_greedy_rejects_unsound_input():
    with pytest.raises(ValueError):
        greedy(DFG.from_tuples([("s", "a", 1), ("a", "t", 1), ("b", "t", 1)], vertices=["s", "a", "b", "t"]))


# --- Edmonds and TWE ---------------------------------------------------------------------

def is_arborescence(vertices, edges, root):
    incoming = {}
    for e in edges:
        incoming.setdefault(e.to_vertex, []).append(e)
    if any(len(x) != 1 for x in incoming.values()) or root in incoming:
        return False
    if set(incoming) != set(vertices) - {root}:
        return False
    g = DFG(vertices, edges)
    return set(g.reachable_from(root)) == set(vertices)


@pytest.mark.parametrize("seed", range(30))
def test_arborescence_is_maximum_like_networkx(seed):
    rng = random.Random(seed)
    g = random_sound_dfg(rng, rng.randint(2, 10), rng.uniform(0.2, 0.7), max_w=rng.choice([3, 50]))
    root = g.vertex("s")
    arb = spanning_arborescence(list(g.vertices), g.edges, root)
    assert is_arborescence(list(g.vertices), arb, root)
    nxg = nx.DiGraph()
    nxg.add_weighted_edges_from((e.from_vertex.name, e.to_vertex.name, e.weight) for e in g.edges)
    ref = nx.maximum_spanning_arborescence(nxg, attr="weight", preserve_attrs=True)
    assert sum(e.weight for e in arb) == sum(d["weight"] for *_, d in ref.edges(data=True))


def test_arborescence_contracts_a_cycle():
    g = DFG.from_tuples([("r", "A", 10), ("r", "B", 2), ("A", "B", 15), ("B", "C", 10), ("C", "A", 8),
                         ("C", "D", 12)])
    arb = spanning_arborescence(list(g.vertices), g.edges, g.vertex("r"))
    assert sorted(triples(arb)) == [("A", "B", 15), ("B", "C", 10), ("C", "D", 12), ("r", "A", 10)]


def test_arborescence_ties_take_first_edge_in_list_order():
    g = DFG.from_tuples([("r", "b", 4), ("r", "a", 4), ("a", "x", 7), ("b", "x", 7)])
    arb = spanning_arborescence(list(g.vertices), g.edges, g.vertex("r"))
    assert ("a", "x", 7) in triples(arb)
    g2 = DFG.from_tuples([("r", "b", 4), ("r", "a", 4), ("b", "x", 7), ("a", "x", 7)])
    assert ("b", "x", 7) in triples(spanning_arborescence(list(g2.vertices), g2.edges, g2.vertex("r")))
    with pytest.raises(ValueError):
        spanning_arborescence(list(g.vertices), [*g.edges, Edge(g.vertex("a"), g.vertex("a"), 1)], g.vertex("r"))


@pytest.mark.parametrize("seed", range(20))
def test_twe_structure(seed):
    rng = random.Random(200 + seed)
    g = random_sound_dfg(rng, rng.randint(2, 9), 0.45, loops=True)
    lst = twe_edge_list(g)
    n = g.vertex_count
    assert len(lst) == 2 * (n - 1)
    fw, bw = lst[: n - 1], lst[n - 1:]
    assert is_arborescence(list(g.vertices), fw, g.vertex("s"))
    assert is_arborescence(list(g.vertices), [e.reversed() for e in bw], g.vertex("t"))
    model = twe_graph(g)
    assert is_sound(model) and model.edge_count == len(set(lst)) and set(model.edges) <= set(g.edges)
    tg = twe_greedy(g)
    assert is_sound(tg) and set(tg.edges) <= set(model.edges)


# --- widest paths and our SMf -----------------------------------------------------------

def brute_force_capacity(g, root):
    cap = {v: -math.inf for v in g.vertices}
    cap[root] = math.inf
    for _ in range(g.vertex_count):                    # Bellman-Ford style relaxation
        for e in g.edges:
            if not e.is_self_loop:
                cap[e.to_vertex] = max(cap[e.to_vertex], min(cap[e.from_vertex], e.weight))
    return cap


@pytest.mark.parametrize("seed", range(30))
def test_widest_path_capacities_and_tree(seed):
    rng = random.Random(300 + seed)
    g = random_sound_dfg(rng, rng.randint(2, 10), 0.4, max_w=rng.choice([3, 20]), loops=True)
    root = g.vertex("s")
    cap, best = widest_path_capacities(g, root)
    assert cap == brute_force_capacity(g, root)
    assert set(best) == set(g.vertices) - {root}
    for v in best:                                     # following best edges reaches the root widely
        seen, x, width = set(), v, math.inf
        while x != root:
            assert x not in seen
            seen.add(x)
            e = best[x]
            width = min(width, e.weight)
            x = e.from_vertex
        assert width == cap[v]


def test_widest_path_ignores_order_of_edges():
    edges = [("s", "a", 5), ("s", "b", 5), ("a", "c", 3), ("b", "c", 3), ("c", "t", 9)]
    g1, g2 = DFG.from_tuples(edges), DFG.from_tuples(list(reversed(edges)), vertices=["s", "a", "b", "c", "t"])
    _, b1 = widest_path_capacities(g1, g1.vertex("s"))
    _, b2 = widest_path_capacities(g2, g2.vertex("s"))
    assert {v.name: triples([e])[0] for v, e in b1.items()} == {v.name: triples([e])[0] for v, e in b2.items()}


@pytest.mark.parametrize("seed", range(15))
def test_smf_dijkstra_is_sound(seed):
    rng = random.Random(400 + seed)
    g = random_sound_dfg(rng, rng.randint(2, 9), 0.4, loops=True)
    m = smf_dijkstra(g)
    assert is_sound(m) and set(m.edges) <= set(g.without_self_loops().edges)


# --- SMf certificate ---------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(25))
def test_smf_certificate_accepts_our_smf_and_rejects_perturbations(seed):
    from dfgx.heuristics import smf_candidates, smf_certificate
    rng = random.Random(500 + seed)
    g = random_sound_dfg(rng, rng.randint(2, 9), 0.45, max_w=rng.choice([2, 3, 9]), loops=True)
    m = smf_dijkstra(g)
    cert = smf_certificate(g, m)
    assert cert.valid, cert.reason
    assert cert.forced <= set(m.edges)
    slots, _, _ = smf_candidates(g)
    candidates = {e for c in slots.values() for e in c}
    for e in g.without_self_loops().edges:
        if e not in m.edges and e not in candidates and e not in cert.frequent:
            assert not smf_certificate(g, m.with_edges([*m.edges, e])).valid
    for e in cert.forced - cert.frequent:
        assert not smf_certificate(g, m.with_edges(x for x in m.edges if x != e)).valid


def test_smf_certificate_on_a_tie():
    from dfgx.heuristics import smf_certificate
    # Two equally wide routes s->a->t and s->b->t: the incoming slot of t and the outgoing slot
    # of s are tied. The weak cross edge a->b is no slot's candidate.
    g = DFG.from_tuples([("s", "a", 4), ("s", "b", 4), ("a", "t", 4), ("b", "t", 4), ("a", "b", 1)])
    base = [e for e in g.edges if e.weight == 4]
    assert smf_certificate(g, g.with_edges(base)).valid
    assert not smf_certificate(g, g).valid                       # a->b cannot be explained
    assert "not in the full DFG" in smf_certificate(g, DFG.from_tuples([("s", "t", 1)], vertices=["s", "a", "b", "t"])).reason
