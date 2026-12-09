"""Split Miner filtering (SMf) and SMf+G as used by Chapela-Campa et al. [1].

[1] took SMf models from Split Miner (``filterWithGuarantees``, percentile 1.0) and
published them; SMf+G is Greedy run on those models after reading them from TGF (so the
tie-breaking order is the name order of :func:`dfgx.model.ref1_edge_order`).

The article uses the published SMf models (:func:`smf_published`). Our re-implementation
(:func:`smf_dijkstra`) keeps, for every vertex, the incoming edge of a widest path from the
start and the outgoing edge of a widest path to the end. It gives the same capacities as
Split Miner but breaks ties between equally wide paths differently, so on tie-heavy logs
its edge set differs from the published model by a few edges (6 of the 13 logs; see the
regression tests). It is kept for documentation and tests only.

[1]'s percentile filter (keep every edge at least as frequent as the most frequent
incoming or outgoing edge of some vertex) adds no edge on the 13 logs and is omitted.

Why the published SMf cannot be reproduced exactly: Split Miner breaks ties by iterating a
``HashSet`` of edges whose class does not override ``hashCode``, so the order depends on
JVM identity hash codes of the run. Re-running the original jar of [1] on the same DFGs
gave different, equally valid graphs on 6 of 11 logs, and on BPIC 2011 and 2015 none of
the runs matched the published model. Instead, :func:`smf_certificate`
verifies that a model is *a* valid SMf result: every edge is a best edge of a widest path
under some tie-breaking.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from ..io.tgf import read_tgf
from ..model import DFG, Edge, Vertex, ref1_edge_order
from ..soundness import check_sound
from .greedy import greedy
from .widest_path import widest_path_capacities


def smf_published(path: str | os.PathLike, full: DFG | None = None) -> DFG:
    """Read a published SMf model of [1]; if ``full`` is given, check it is a spanning subgraph."""
    model, _ = read_tgf(path)
    check_sound(model, what=f"SMf model {path}")
    if full is not None:
        if set(model.vertices) != set(full.vertices) or not set(model.edges) <= set(full.edges):
            raise ValueError(f"SMf model {path} is not a spanning subgraph of the full DFG")
    return model


def smf_greedy(smf_model: DFG) -> DFG:
    """SMf+G: Greedy on an SMf model whose edges are in TGF reading order (as in [1])."""
    return greedy(smf_model.with_edges(ref1_edge_order(smf_model.edges)))


def smf_dijkstra(dfg: DFG) -> DFG:
    """Our SMf: union of widest-path arborescences towards every vertex (see the module note).

    Edges are returned in TGF reading order, as if the model had been written and read back.
    """
    check_sound(dfg, what="input DFG")
    graph = dfg.without_self_loops()
    source = next(v for v in graph.vertices if graph.in_degree(v) == 0)
    sink = next(v for v in graph.vertices if graph.out_degree(v) == 0)
    _, best_in = widest_path_capacities(graph, source)
    _, best_in_rev = widest_path_capacities(graph.reversed(), sink)
    selected = set(best_in.values()) | {e.reversed() for e in best_in_rev.values()}
    return graph.with_edges(ref1_edge_order(selected))


@dataclass(frozen=True)
class SmfCertificate:
    """Result of :func:`smf_certificate`."""

    valid: bool
    reason: str | None
    n_slots: int                       # one incoming slot per non-start vertex, one outgoing per non-end vertex
    n_tied_slots: int                  # slots with more than one candidate edge in the full DFG
    forced: frozenset[Edge]            # sole candidate of an untied slot: every SMf result contains it
    tied_candidates: frozenset[Edge]   # candidates of tied slots: the only edges on which SMf results may differ
    frequent: frozenset[Edge]          # edges kept by the percentile rule (weight >= the heaviest edge)


def smf_candidates(full: DFG) -> tuple[dict[tuple[str, Vertex], list[Edge]], Vertex, Vertex]:
    """Candidate edges of every SMf slot.

    The incoming slot of a vertex ``v`` (not the start) may be filled by any edge ``(u, v)``
    that is tight for the widest-path capacities from the start,
    ``min(cap(u), w) == cap(v)``; the outgoing slot of ``u`` (not the end) by any edge
    ``(u, v)`` tight for the capacities towards the end. Split Miner fills each slot with
    one of these; which one, when there are several, depends on its iteration order.
    """
    graph = full.without_self_loops()
    source = next(v for v in graph.vertices if graph.in_degree(v) == 0)
    sink = next(v for v in graph.vertices if graph.out_degree(v) == 0)
    cap_f, _ = widest_path_capacities(graph, source)
    cap_b, _ = widest_path_capacities(graph.reversed(), sink)
    slots: dict[tuple[str, Vertex], list[Edge]] = {}
    for v in graph.vertices:
        if v != source:
            slots[("in", v)] = [e for e in graph.in_edges(v) if min(cap_f[e.from_vertex], e.weight) == cap_f[v]]
        if v != sink:
            slots[("out", v)] = [e for e in graph.out_edges(v) if min(cap_b[e.to_vertex], e.weight) == cap_b[v]]
    return slots, source, sink


def smf_certificate(full: DFG, model: DFG) -> SmfCertificate:
    """Check that ``model`` is a possible SMf result for ``full`` (any tie-breaking).

    ``model`` is valid when it is a spanning subgraph of ``full`` (without self-loops) and its
    edges can be assigned to slots so that every slot holds one of its candidates from the
    model and every model edge, except those kept by the percentile rule, holds at least
    one slot. The assignment is a bipartite matching (model edges to slots), found with
    augmenting paths; unmatched slots take any candidate they have in the model.
    """
    graph = full.without_self_loops()
    slots, _, _ = smf_candidates(full)
    tied = {k for k, c in slots.items() if len(c) > 1}
    forced = frozenset(c[0] for k, c in slots.items() if len(c) == 1)
    tied_candidates = frozenset(e for k in tied for e in slots[k])
    w_max = max(e.weight for e in graph.edges)
    frequent = frozenset(e for e in graph.edges if e.weight >= w_max)

    def result(valid: bool, reason: str | None = None) -> SmfCertificate:
        return SmfCertificate(valid, reason, len(slots), len(tied), forced, tied_candidates, frequent)

    edges = set(model.edges)
    if set(model.vertices) != set(graph.vertices):
        return result(False, "vertex sets differ")
    if not edges <= set(graph.edges):
        return result(False, f"edges not in the full DFG: {sorted(edges - set(graph.edges), key=repr)}")
    in_model = {k: [e for e in c if e in edges] for k, c in slots.items()}
    empty = [k for k, c in in_model.items() if not c]
    if empty:
        return result(False, f"slots without a candidate in the model: {empty[:5]}")
    to_cover = [e for e in model.edges if e not in frequent]
    options: dict[Edge, list[tuple[str, Vertex]]] = {e: [] for e in to_cover}
    for k, c in in_model.items():
        for e in c:
            if e in options:
                options[e].append(k)
    unexplained = [e for e, ks in options.items() if not ks]
    if unexplained:
        return result(False, f"edges that are no slot's candidate: {unexplained[:5]}")
    slot_of: dict[tuple[str, Vertex], Edge] = {}

    def augment(e: Edge, seen: set) -> bool:          # Kuhn's augmenting path
        for k in options[e]:
            if k not in seen:
                seen.add(k)
                if k not in slot_of or augment(slot_of[k], seen):
                    slot_of[k] = e
                    return True
        return False

    for e in to_cover:
        if not augment(e, set()):
            return result(False, f"edge {e} cannot be given its own slot")
    return result(True)
