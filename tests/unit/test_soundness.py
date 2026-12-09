import pytest

from dfgx.model import DFG
from dfgx.soundness import (TerminalError, check_sound, end_vertices, is_sound, is_spanning_subgraph,
                            start_vertices, terminals)


def g(*edges, vertices=None):
    return DFG.from_tuples(edges, vertices=vertices)


def test_terminals_unique_and_named():
    d = g(("|>", "a", 1), ("a", "[]", 1))
    s, t = terminals(d, "|>", "[]")
    assert (s.name, t.name) == ("|>", "[]")
    with pytest.raises(TerminalError):
        terminals(d, source_name="source")
    with pytest.raises(TerminalError):
        terminals(d, sink_name="sink")


def test_terminals_must_be_unique():
    two_starts = g(("s1", "a", 1), ("s2", "a", 1), ("a", "t", 1))
    assert [v.name for v in start_vertices(two_starts)] == ["s1", "s2"]
    with pytest.raises(TerminalError):
        terminals(two_starts)
    two_ends = g(("s", "a", 1), ("a", "t1", 1), ("a", "t2", 1))
    assert len(end_vertices(two_ends)) == 2
    with pytest.raises(TerminalError):
        terminals(two_ends)
    assert not is_sound(two_starts) and not is_sound(two_ends)


def test_soundness():
    sound = g(("s", "a", 1), ("a", "b", 1), ("b", "a", 1), ("b", "t", 1))
    assert is_sound(sound)
    # 'c' has an incoming edge from a cycle but cannot reach t: not sound
    trap = g(("s", "a", 1), ("a", "t", 1), ("a", "c", 1), ("c", "c", 1))
    assert not is_sound(trap)
    # 'c' cannot be reached from s (its only incoming edge is a self-loop)
    unreachable = g(("s", "a", 1), ("a", "t", 1), ("c", "c", 1), ("c", "t", 1))
    assert not is_sound(unreachable)
    with pytest.raises(ValueError, match="not reachable"):
        check_sound(unreachable)
    with pytest.raises(ValueError, match="cannot reach"):
        check_sound(trap)
    assert [v.name for v in check_sound(sound, "s", "t")] == ["s", "t"]


def test_spanning_subgraph():
    full = g(("s", "a", 2), ("a", "t", 3), ("s", "t", 1))
    sub = full.with_edges(full.edges[:2])
    assert is_spanning_subgraph(sub, full)
    other_weight = full.with_edges([*sub.edges[:1], type(sub.edges[1])(sub.edges[1].u, sub.edges[1].v, 9)])
    assert not is_spanning_subgraph(other_weight, full)
    assert not is_spanning_subgraph(g(("s", "t", 1)), full)
