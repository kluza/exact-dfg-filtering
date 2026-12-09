"""Gates before any quality metric: the log induces the full DFG, the model is a sound spanning
sub-DFG of it.

The full DFGs of [1] were discovered from the same logs, so the DFG induced by the variants
(with the terminals and self-loops) must equal the full DFG edge by edge and weight by
weight; a mismatch means a wrong log, a wrong lifecycle filter or a wrong file.
"""
from __future__ import annotations

from collections import Counter

from ..model import DFG
from ..soundness import check_sound, terminals
from .xes import Variants


class GateError(ValueError):
    """A log or a model fails a gate; the metric must not be computed."""


def induced_edges(variants: Variants, source: str, sink: str) -> Counter:
    """Directly-follows counts of the variants, with the terminals added to every trace."""
    edges: Counter = Counter()
    for variant, count in variants.items():
        seq = (source, *variant, sink)
        for a, b in zip(seq, seq[1:]):
            edges[(a, b)] += count
    return edges


def check_log_matches_dfg(variants: Variants, full: DFG) -> None:
    """Raise :class:`GateError` unless the log induces exactly ``full`` (self-loops included)."""
    source, sink = terminals(full)
    names = {v.name for v in full.vertices}
    for variant in variants:
        clash = {source.name, sink.name} & set(variant)
        if clash:
            raise GateError(f"an activity of the log has a terminal name: {sorted(clash)}")
    log_edges = induced_edges(variants, source.name, sink.name)
    dfg_edges: Counter = Counter()
    for e in full.edges:
        dfg_edges[(e.from_vertex.name, e.to_vertex.name)] += e.weight
    if log_edges != dfg_edges:
        only_log = set(log_edges) - set(dfg_edges)
        only_dfg = set(dfg_edges) - set(log_edges)
        other = [k for k in set(log_edges) & set(dfg_edges) if log_edges[k] != dfg_edges[k]]
        acts = {a for v in variants for a in v}
        raise GateError(
            f"the log does not induce the full DFG: {len(only_log)} edges only in the log, {len(only_dfg)} only "
            f"in the DFG, {len(other)} with another weight; activities only in the log: "
            f"{sorted(acts - names)[:5]}, only in the DFG: {sorted(names - acts - {source.name, sink.name})[:5]}")


def check_model(model: DFG, full: DFG) -> None:
    """Raise :class:`GateError` unless ``model`` is a sound spanning sub-DFG of ``full``.

    Spanning: the same vertices. Sub-DFG: every edge of the model is an edge of ``full``
    with the same weight. Sound: one start and one end (the terminals of ``full``), every
    vertex on a start-end path.
    """
    if {v.name for v in model.vertices} != {v.name for v in full.vertices}:
        raise GateError("the model does not have the vertices of the full DFG")
    full_w = {(e.from_vertex.name, e.to_vertex.name): e.weight for e in full.edges}
    bad = [(e.from_vertex.name, e.to_vertex.name) for e in model.edges
           if full_w.get((e.from_vertex.name, e.to_vertex.name)) != e.weight]
    if bad:
        raise GateError(f"{len(bad)} model edges are not edges of the full DFG with the same weight: {bad[:3]}")
    source, sink = terminals(full)
    try:
        check_sound(model, source.name, sink.name, what="model")
    except ValueError as exc:
        msg = str(exc)
        raise GateError(msg if "not sound" in msg else f"model is not sound: {msg}") from None
