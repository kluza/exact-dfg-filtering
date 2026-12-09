"""Maximum spanning arborescence (Chu-Liu/Edmonds), order-faithful port of
``getSpanningArborescence`` in ``TwoWaysEdmonds.kt`` of Chapela-Campa et al. [1].

Ties are resolved exactly as in [1], by list order and never by names:

* the incoming edge chosen for a vertex is the *first* maximum-weight edge in the current
  edge list (Kotlin ``maxByOrNull``); vertices are visited in vertex order;
* the minimum cycle edge is the first minimum in the cycle's edge list (``minByOrNull``);
* contraction keeps the list order of the edges (a contracted edge takes the place of the
  original edge); a collapsed cycle is appended at the end of the vertex order;
* cycles are found by pruning vertices without incoming or outgoing edges and taking the
  weakly connected components in order;
* the edge-renaming history is a map keyed by the contracted edge (endpoints and weight),
  so when two edges contract to equal edges the last one wins, as in Kotlin.

Contracted weights can be negative, so the algorithm works on its own lightweight edge
records and returns model :class:`~dfgx.model.Edge` objects only for the final result.
Collapsed cycles are separate objects and can never coincide with an activity (in [1] they
are vertices named ``cycle<n>``, which would clash with an activity of that name; no such
activity exists in the studied logs).
"""
from __future__ import annotations

from collections import deque
from typing import NamedTuple

from ..model import Edge, OrderedSet, Vertex


class _Cycle:
    """A collapsed cycle (``Vertex("cycle<n>")`` in [1])."""

    __slots__ = ("n",)

    def __init__(self, n: int):
        self.n = n

    def __repr__(self) -> str:
        return f"cycle{self.n}"


class _E(NamedTuple):
    frm: object
    to: object
    weight: int


def _connected_component(vertices: OrderedSet, edges: list[_E], start) -> tuple[OrderedSet, list[_E]]:
    """``getSubgraphConnectedTo``: breadth-first over both directions; vertices in visiting order."""
    out_nb: dict = {v: [] for v in vertices}
    in_nb: dict = {v: [] for v in vertices}
    for e in edges:
        out_nb[e.frm].append(e.to)
        in_nb[e.to].append(e.frm)
    visited = OrderedSet()
    queue = deque([start])
    while queue:
        v = queue.popleft()
        if v in visited:
            continue
        visited.add(v)
        queue.extend(w for w in out_nb[v] if w not in visited)
        queue.extend(w for w in in_nb[v] if w not in visited)
    return visited, [e for e in edges if e.frm in visited and e.to in visited]


def _arborescence_cycles(vertices: OrderedSet, edges: list[_E]) -> list[tuple[OrderedSet, list[_E]]]:
    """``getArborescenceCycles``: the cycles of a graph with at most one incoming edge per vertex."""
    while True:
        tos = {e.to for e in edges}
        fully = OrderedSet(e.frm for e in edges) & tos          # order of first appearance as a source
        edges = [e for e in edges if e.frm in fully and e.to in fully]
        vertices = fully
        froms_now, tos_now = {e.frm for e in edges}, {e.to for e in edges}
        if not any(v not in froms_now or v not in tos_now for v in fully):
            break
    cycles = []
    visited = OrderedSet()
    while set(visited) != set(vertices):
        start = next(v for v in vertices if v not in visited)
        cyc_vertices, cyc_edges = _connected_component(vertices, edges, start)
        visited |= cyc_vertices
        cycles.append((cyc_vertices, cyc_edges))
    return cycles


def _best_incoming(vertices: OrderedSet, edges: list[_E], root) -> list[_E]:
    incoming: dict = {v: [] for v in vertices}
    for e in edges:
        incoming[e.to].append(e)
    chosen = []
    for v in vertices:
        if v != root and incoming[v]:
            chosen.append(max(incoming[v], key=lambda e: e.weight))   # first maximum in list order
    return chosen


def spanning_arborescence(vertices, edges, root: Vertex) -> list[Edge]:
    """Edges of a maximum-weight spanning arborescence rooted at ``root``, in the order of [1].

    ``vertices`` and ``edges`` are taken in the given order (it decides ties). Every vertex
    must be reachable from ``root``; self-loops must be removed beforehand.
    """
    vertices = OrderedSet(vertices)
    current = [_E(e.from_vertex, e.to_vertex, e.weight) for e in edges]
    if any(e.frm == e.to for e in current):
        raise ValueError("remove self-loops before computing an arborescence")
    cycles_stack: list[tuple[_Cycle, OrderedSet, list[_E]]] = []
    history_stack: list[dict[_E, _E]] = []
    counter = 0
    while True:
        arborescence = _best_incoming(vertices, current, root)
        cycles = _arborescence_cycles(vertices, arborescence)
        if not cycles:
            break
        for cyc_vertices, cyc_edges in cycles:
            collapsed = _Cycle(counter)
            counter += 1
            cycles_stack.append((collapsed, cyc_vertices, cyc_edges))
            history: dict[_E, _E] = {}
            min_w = min(cyc_edges, key=lambda e: e.weight).weight
            in_w = {}
            for e in cyc_edges:                                # cycle.edges.find { it.to == v }
                in_w.setdefault(e.to, e.weight)
            contracted = []
            for e in current:
                f_in, t_in = e.frm in cyc_vertices, e.to in cyc_vertices
                if not f_in and not t_in:
                    contracted.append(e)
                elif not f_in and t_in:
                    new = _E(e.frm, collapsed, e.weight + min_w - in_w[e.to])
                    history[new] = e                           # last writer wins
                    contracted.append(new)
                elif f_in and not t_in:
                    new = _E(collapsed, e.to, e.weight)
                    history[new] = e
                    contracted.append(new)
                # edges inside the cycle are dropped
            vertices = (vertices - cyc_vertices) | OrderedSet([collapsed])
            current = contracted
            history_stack.append(history)

    result = arborescence
    while cycles_stack:
        collapsed, cyc_vertices, cyc_edges = cycles_stack.pop()
        history = history_stack.pop()
        new_edges = [history.get(e, e) for e in result]
        targets = {e.to for e in new_edges}
        result = new_edges + [e for e in cyc_edges if e.to not in targets]

    out = []
    for e in result:
        if isinstance(e.frm, _Cycle) or isinstance(e.to, _Cycle):  # pragma: no cover - defensive
            raise AssertionError("unexpanded cycle in the arborescence")
        out.append(Edge(e.frm, e.to, e.weight))
    return out
