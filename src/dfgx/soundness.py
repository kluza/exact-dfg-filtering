"""Terminals and soundness of a DFG.

A DFG is *sound* when it has exactly one start vertex (no incoming edges) and exactly one
end vertex (no outgoing edges), and every vertex lies on a path from the start to the end
(as in Chapela-Campa et al. [1]). In the TGF files of [1] the start
is named ``|>`` and the end ``[]``; the synthetic examples use ``source`` and ``sink``.
"""
from __future__ import annotations

from .model import DFG, Vertex

class TerminalError(ValueError):
    """The DFG does not have exactly one start and one end vertex (or they are misnamed)."""


def start_vertices(dfg: DFG) -> list[Vertex]:
    """Vertices without incoming edges, in vertex order."""
    return [v for v in dfg.vertices if dfg.in_degree(v) == 0]


def end_vertices(dfg: DFG) -> list[Vertex]:
    """Vertices without outgoing edges, in vertex order."""
    return [v for v in dfg.vertices if dfg.out_degree(v) == 0]


def terminals(dfg: DFG, source_name: str | None = None,
              sink_name: str | None = None) -> tuple[Vertex, Vertex]:
    """The unique start and end vertex.

    Raises :class:`TerminalError` if there is not exactly one vertex without incoming
    edges and exactly one without outgoing edges, or if ``source_name``/``sink_name`` are
    given and do not match.
    """
    starts, ends = start_vertices(dfg), end_vertices(dfg)
    if len(starts) != 1:
        raise TerminalError(f"expected exactly one start vertex, found {len(starts)}: {starts}")
    if len(ends) != 1:
        raise TerminalError(f"expected exactly one end vertex, found {len(ends)}: {ends}")
    source, sink = starts[0], ends[0]
    if source_name is not None and source.name != source_name:
        raise TerminalError(f"start vertex is {source.name!r}, expected {source_name!r}")
    if sink_name is not None and sink.name != sink_name:
        raise TerminalError(f"end vertex is {sink.name!r}, expected {sink_name!r}")
    return source, sink


def unreachable(dfg: DFG, source: Vertex, sink: Vertex) -> tuple[list[Vertex], list[Vertex]]:
    """Vertices not reachable from ``source`` and vertices that cannot reach ``sink``."""
    fwd, bwd = dfg.reachable_from(source), dfg.co_reachable_to(sink)
    return ([v for v in dfg.vertices if v not in fwd],
            [v for v in dfg.vertices if v not in bwd])


def is_sound(dfg: DFG, source_name: str | None = None, sink_name: str | None = None) -> bool:
    """True when the DFG has unique terminals and every vertex lies on a start-end path."""
    try:
        source, sink = terminals(dfg, source_name, sink_name)
    except TerminalError:
        return False
    not_fwd, not_bwd = unreachable(dfg, source, sink)
    return not not_fwd and not not_bwd


def check_sound(dfg: DFG, source_name: str | None = None, sink_name: str | None = None,
                what: str = "DFG") -> tuple[Vertex, Vertex]:
    """Like :func:`is_sound` but raises ``ValueError`` with the reason; returns the terminals."""
    source, sink = terminals(dfg, source_name, sink_name)
    not_fwd, not_bwd = unreachable(dfg, source, sink)
    if not_fwd:
        raise ValueError(f"{what} is not sound: not reachable from {source}: {not_fwd}")
    if not_bwd:
        raise ValueError(f"{what} is not sound: cannot reach {sink}: {not_bwd}")
    return source, sink


def is_spanning_subgraph(model: DFG, full: DFG) -> bool:
    """Same vertex set as ``full`` and every edge of ``model`` is an edge of ``full``."""
    return set(model.vertices) == set(full.vertices) and set(model.edges) <= set(full.edges)
