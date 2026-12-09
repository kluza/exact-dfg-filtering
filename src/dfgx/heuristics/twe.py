"""Two Ways Edmonds (TWE) and TWE+G of Chapela-Campa et al. [1], ports of
``TwoWaysEdmonds.kt`` and ``TwoWaysEdmondsGreedy.kt``.

TWE is the union of the maximum spanning arborescence rooted at the start vertex and the
maximum spanning arborescence of the reversed graph rooted at the end vertex (reversed
back). [1] concatenates the two edge lists, so an edge found by both arborescences appears
twice. This matters twice:

* the published TWE files of [1] list such edges twice (:func:`twe_edge_list`);
* TWE+G runs Greedy on this list, copies included (:func:`twe_greedy`).

For edge counts and weights the graph with distinct edges is used (:func:`twe_graph`).
Only the maximising variant is implemented.
"""
from __future__ import annotations

from ..model import DFG, Edge
from ..soundness import check_sound
from .edmonds import spanning_arborescence
from .greedy import greedy


def twe_edge_list(dfg: DFG) -> list[Edge]:
    """Forward arborescence edges followed by backward arborescence edges, copies included."""
    check_sound(dfg, what="input DFG")
    graph = dfg.without_self_loops()
    vertices = list(graph.vertices)
    # [1] looks for the terminals in the input DFG (with self-loops); same vertices as without
    source = next(v for v in vertices if dfg.in_degree(v) == 0)
    sink = next(v for v in vertices if dfg.out_degree(v) == 0)
    forward = spanning_arborescence(vertices, graph.edges, source)
    reversed_graph = graph.reversed()
    backward = [e.reversed() for e in spanning_arborescence(vertices, reversed_graph.edges, sink)]
    return forward + backward


def twe_graph(dfg: DFG) -> DFG:
    """The TWE model: vertices of ``dfg``, distinct edges in first-occurrence order."""
    return dfg.with_edges(twe_edge_list(dfg)).distinct_edges()


def twe_greedy(dfg: DFG) -> DFG:
    """TWE+G: Greedy applied to the TWE edge list (copies included), as in [1]."""
    return greedy(dfg.with_edges(twe_edge_list(dfg)))
