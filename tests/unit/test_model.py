import pytest

from dfgx.model import DFG, Edge, OrderedSet, Vertex, kotlin_string_key, ref1_edge_order


def V(name):
    return Vertex(name)


def test_ordered_set_keeps_kotlin_order():
    a, b = OrderedSet("dcba"), OrderedSet("xbz")
    assert list(a - b) == ["d", "c", "a"]
    assert list(a | b) == ["d", "c", "b", "a", "x", "z"]
    assert list(a & b) == ["b"]
    assert list(a & {"a", "d"}) == ["d", "a"]
    assert a == set("abcd") and OrderedSet("ab") == OrderedSet("ba")
    c = a.copy()
    c.discard("d")
    assert list(c) == ["c", "b", "a"] and "d" in a


def test_vertex_and_edge_validation():
    with pytest.raises(ValueError):
        Vertex("")
    a, b = V("a"), V("b")
    with pytest.raises(TypeError):
        Edge(a, b, 1.0)
    with pytest.raises(TypeError):
        Edge(a, b, True)
    with pytest.raises(ValueError):
        Edge(a, b, -1)
    assert Edge(a, b, 3) == Edge(V("a"), V("b"), 3) != Edge(a, b, 4)
    assert Edge(a, b, 3).reversed() == Edge(b, a, 3)
    assert Edge(a, a, 1).is_self_loop and not Edge(a, b, 1).is_self_loop


def test_dfg_keeps_given_order_and_is_immutable():
    a, b, c = V("a"), V("b"), V("c")
    edges = [Edge(c, a, 1), Edge(a, b, 2), Edge(a, c, 3)]
    g = DFG([c, a, b], edges)
    assert [v.name for v in g.vertices] == ["c", "a", "b"]
    assert g.edges == tuple(edges)                       # no sorting in the constructor
    assert isinstance(g.edges, tuple)
    vs = g.vertices
    vs.add(V("z"))                                       # a copy: the graph is unchanged
    assert g.vertex_count == 3
    assert g.out_edges(a) == (Edge(a, b, 2), Edge(a, c, 3))
    assert g.in_edges(a) == (Edge(c, a, 1),)
    assert list(g.successors(a)) == [b, c] and list(g.predecessors(c)) == [a]
    assert g.total_weight() == 6 and g.edge_count == 3


def test_dfg_rejects_foreign_endpoints():
    with pytest.raises(ValueError):
        DFG([V("a")], [Edge(V("a"), V("b"), 1)])
    with pytest.raises(TypeError):
        DFG([V("a")], [("a", "a", 1)])


def test_derived_graphs_keep_order():
    g = DFG.from_tuples([("a", "a", 5), ("a", "b", 1), ("b", "b", 2), ("a", "b", 1), ("b", "a", 3)])
    assert [v.name for v in g.vertices] == ["a", "b"]
    nl = g.without_self_loops()
    assert [(e.u.name, e.v.name, e.weight) for e in nl.edges] == [("a", "b", 1), ("a", "b", 1), ("b", "a", 3)]
    assert len(g.self_loops()) == 2
    d = g.distinct_edges()
    assert [(e.u.name, e.v.name) for e in d.edges] == [("a", "a"), ("a", "b"), ("b", "b"), ("b", "a")]
    r = nl.reversed()
    assert [(e.u.name, e.v.name) for e in r.edges] == [("b", "a"), ("b", "a"), ("a", "b")]
    assert g.edge_keys() == {("a", "a"), ("a", "b"), ("b", "b"), ("b", "a")}


def test_reachability():
    g = DFG.from_tuples([("s", "a", 1), ("a", "t", 1), ("b", "t", 1)], vertices=["s", "a", "b", "t"])
    s, a, b, t = (g.vertex(n) for n in "sabt")
    assert list(g.reachable_from(s)) == [s, a, t]
    assert set(g.co_reachable_to(t)) == {s, a, b, t}


def test_same_graph_ignores_order_but_not_multiplicity():
    g1 = DFG.from_tuples([("a", "b", 1), ("b", "c", 2)])
    g2 = DFG.from_tuples([("b", "c", 2), ("a", "b", 1)], vertices=["c", "b", "a"])
    g3 = DFG.from_tuples([("a", "b", 1), ("b", "c", 2), ("a", "b", 1)])
    assert g1.same_graph(g2) and not g1.same_graph(g3)


def test_ref1_edge_order_is_stable_and_uses_kotlin_string_order():
    a, b, c = V("a"), V("b"), V("c")
    edges = [Edge(b, a, 1), Edge(a, c, 2), Edge(a, b, 3), Edge(a, b, 3), Edge(a, a, 4)]
    assert ref1_edge_order(edges) == [Edge(a, a, 4), Edge(a, b, 3), Edge(a, b, 3), Edge(a, c, 2), Edge(b, a, 1)]
    # Java compares UTF-16 code units: a non-BMP character (surrogate D83D...) sorts before U+FFFF,
    # whereas Python's code-point order puts it after.
    hi, emoji = "￿", "\U0001F600"
    assert hi < emoji and kotlin_string_key(emoji) < kotlin_string_key(hi)
    x, y = V(hi), V(emoji)
    assert ref1_edge_order([Edge(x, a, 1), Edge(y, a, 1)]) == [Edge(y, a, 1), Edge(x, a, 1)]
