"""Greedy filtering (G) of Chapela-Campa et al. [1], port of ``Greedy.kt``.

Edges are visited in ascending weight; an edge is removed when its source keeps another
outgoing edge, its target keeps another incoming edge, and the graph stays sound (every
vertex reachable from the start and able to reach the end). The result is an
inclusion-minimal sound DFG.

Tie-breaking follows [1] exactly, which is what makes the published models reproducible:

* the visiting order is a *stable* sort by weight of the input edge list, so edges of
  equal weight keep their input order (for a DFG read from TGF: name order; for TWE+G:
  the TWE list, forward arborescence first);
* the input list may contain the same edge twice (TWE+G); removing an edge removes only
  its first copy (Kotlin ``List - element``), and the degree counts include copies.

Only the maximising variant is implemented; [1]'s ``minimum`` flag is not used in the
article.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence

from ..model import DFG, Edge, Vertex
from ..soundness import check_sound


def _reaches(adj: dict[Vertex, dict[Vertex, int]], start: Vertex, target: Vertex) -> bool:
    """Breadth-first search over pairs with a positive copy count; stops at ``target``."""
    if start == target:
        return True
    seen = {start}
    queue = deque([start])
    while queue:
        for w, count in adj[queue.popleft()].items():
            if count > 0 and w not in seen:
                if w == target:
                    return True
                seen.add(w)
                queue.append(w)
    return False


def greedy_edges(vertices: Sequence[Vertex], edges: Sequence[Edge],
                 source: Vertex, sink: Vertex) -> list[Edge]:
    """Core of Greedy on an explicit edge list (order matters, copies allowed, no self-loops).

    The input must be sound. Returns the remaining edges in their input order.

    [1] tests each candidate by checking that *all* vertices stay reachable from the start
    and able to reach the end. Because the graph is sound before the removal, this holds
    exactly when, without the candidate edge ``(u, v)``, ``v`` is still reachable from the
    start and ``u`` can still reach the end (any other vertex that used the edge reaches
    ``v`` or is reached from ``u``). The searches below use this equivalence and stop early;
    the decisions are the same as in [1].
    """
    current = list(edges)
    out_deg: Counter = Counter(e.from_vertex for e in current)
    in_deg: Counter = Counter(e.to_vertex for e in current)
    fwd: dict[Vertex, dict[Vertex, int]] = {v: {} for v in vertices}   # copies of each pair
    bwd: dict[Vertex, dict[Vertex, int]] = {v: {} for v in vertices}
    for e in current:
        fwd[e.from_vertex][e.to_vertex] = fwd[e.from_vertex].get(e.to_vertex, 0) + 1
        bwd[e.to_vertex][e.from_vertex] = bwd[e.to_vertex].get(e.from_vertex, 0) + 1
    for edge in sorted(edges, key=lambda e: e.weight):          # stable: ties keep list order
        u, v = edge.from_vertex, edge.to_vertex
        if out_deg[u] > 1 and in_deg[v] > 1:
            fwd[u][v] -= 1
            bwd[v][u] -= 1
            if _reaches(fwd, source, v) and _reaches(bwd, sink, u):
                current.remove(edge)                            # first copy only (Kotlin `list - edge`)
                out_deg[u] -= 1
                in_deg[v] -= 1
            else:
                fwd[u][v] += 1
                bwd[v][u] += 1
    return current


def greedy(dfg: DFG) -> DFG:
    """Greedy filtering of a sound DFG (``filterEdgesGreedy`` in [1]).

    Self-loops are removed first, as in [1]. The edge order of ``dfg`` is the tie-breaking
    order. The result keeps the vertices of ``dfg`` and lists the remaining edges in input
    order; copies of an edge that survive are kept, as in [1] (this happens only for list
    inputs with repeats and never in the published models).
    """
    check_sound(dfg, what="input DFG")
    graph = dfg.without_self_loops()
    vertices = list(graph.vertices)
    # [1]: root/sink = first vertex (in vertex order) without incoming/outgoing edges
    source = next(v for v in vertices if graph.in_degree(v) == 0)
    sink = next(v for v in vertices if graph.out_degree(v) == 0)
    return graph.with_edges(greedy_edges(vertices, graph.edges, source, sink))
