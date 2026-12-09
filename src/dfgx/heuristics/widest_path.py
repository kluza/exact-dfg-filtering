"""Widest (maximum-bottleneck) paths, used by our re-implementation of SMf."""
from __future__ import annotations

import heapq
import math
from collections import deque

from ..model import DFG, Edge, Vertex


def widest_path_capacities(dfg: DFG, root: Vertex) -> tuple[dict[Vertex, float], dict[Vertex, Edge]]:
    """Bottleneck capacities from ``root`` and a best incoming edge of every reachable vertex.

    The capacity of a path is the weight of its lightest edge; ``capacity[v]`` is the largest
    capacity over all paths from ``root`` to ``v`` (``-inf`` if unreachable, ``inf`` for the
    root). Capacities are computed with a max-priority-queue variant of Dijkstra's algorithm
    and coincide with those of Split Miner's filtering (Augusto et al.), which uses a FIFO
    label-correcting search.

    ``best_incoming[v]`` is a *tight* edge ``(u, v)`` (``min(capacity[u], w) == capacity[v]``)
    whose source is fewer tight-edge hops from ``root`` than ``v`` (hops by breadth-first
    search over tight edges), so the chosen edges form an arborescence of widest paths.
    Among candidates the heavier edge wins, then the larger source name. Split Miner breaks
    such ties by hash-set iteration order, which is arbitrary, so on tied vertices the
    selected edges can differ from its output.

    Self-loops are ignored. For capacities towards the end vertex, call this on the
    reversed DFG; the returned edges then belong to the reversed graph.
    """
    capacity: dict[Vertex, float] = {v: -math.inf for v in dfg.vertices}
    capacity[root] = math.inf
    counter = 0
    heap = [(-math.inf, counter, root)]
    while heap:
        neg, _, u = heapq.heappop(heap)
        cap_u = -neg
        if cap_u < capacity[u]:
            continue
        for e in dfg.out_edges(u):
            v = e.to_vertex
            new_cap = min(cap_u, e.weight)
            if new_cap > capacity[v]:
                capacity[v] = new_cap
                counter += 1
                heapq.heappush(heap, (-new_cap, counter, v))

    def tight(e: Edge) -> bool:
        return (not e.is_self_loop and capacity[e.to_vertex] != -math.inf
                and min(capacity[e.from_vertex], e.weight) == capacity[e.to_vertex])

    tight_out: dict[Vertex, list[Edge]] = {v: [] for v in dfg.vertices}
    for e in dfg.edges:
        if tight(e):
            tight_out[e.from_vertex].append(e)
    hops: dict[Vertex, float] = {v: math.inf for v in dfg.vertices}
    hops[root] = 0
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for e in tight_out[u]:
            if hops[e.to_vertex] == math.inf:
                hops[e.to_vertex] = hops[u] + 1
                queue.append(e.to_vertex)

    best: dict[Vertex, Edge] = {}
    for e in dfg.edges:
        u, v = e.from_vertex, e.to_vertex
        if v == root or not tight(e) or hops[u] >= hops[v]:
            continue
        cur = best.get(v)
        if cur is None or (e.weight, u.name) > (cur.weight, cur.from_vertex.name):
            best[v] = e
    return capacity, best
