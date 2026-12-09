"""Alignment-based fitness of a DFG model on the variants of a log.

The alignments are pm4py's optimal DFG alignments with its standard costs (a log move or a
model move costs 10 000, a synchronous move 0); ``bwc`` is the cost of the worst
alignment of a trace (all its events as log moves plus the shortest start-end path of the
model as model moves). One alignment is computed per variant and weighted by the number of
its traces. Two values come from the same alignments:

* ``trace_fitness`` = Σ_σ n_σ (1 − cost(σ)/bwc(σ)) / Σ_σ n_σ, the mean fitness of the traces (the
  measure of the article, as reported in [1]);
* ``log_fitness`` = 1 − Σ_σ n_σ cost(σ) / Σ_σ n_σ bwc(σ), the fitness of the whole log (a
  robustness check).

Both are exact fractions of the integer costs; the floats are derived from them.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from fractions import Fraction

from ..model import DFG
from ..soundness import terminals
from .xes import Variants

METRIC_VERSION = "dfgx-fitness/1 (pm4py DFG alignments, standard costs, one alignment per variant)"


@dataclass(frozen=True)
class Fitness:
    log_fitness: float
    trace_fitness: float
    cost: int                   # Σ n_σ cost(σ), pm4py cost units
    bwc: int                    # Σ n_σ bwc(σ)
    trace_fitness_num: int      # trace_fitness as an exact fraction num / den
    trace_fitness_den: int
    n_variants: int
    n_traces: int
    pm4py_version: str
    metric_version: str
    seconds: float

    @property
    def log_fitness_exact(self) -> Fraction:
        return 1 - Fraction(self.cost, self.bwc)

    @property
    def trace_fitness_exact(self) -> Fraction:
        return Fraction(self.trace_fitness_num, self.trace_fitness_den)

    def as_dict(self) -> dict:
        return asdict(self)


def to_pm4py(model: DFG) -> tuple[dict, dict, dict]:
    """pm4py's DFG form: activity edges, start activities and end activities with weights."""
    source, sink = terminals(model)
    dfg, start, end = {}, {}, {}
    for e in model.edges:
        u, v = e.from_vertex, e.to_vertex
        if u == source and v == sink:
            raise ValueError("an edge from the start to the end (empty trace) has no pm4py form")
        if u == source:
            start[v.name] = e.weight
        elif v == sink:
            end[u.name] = e.weight
        else:
            dfg[(u.name, v.name)] = e.weight
    return dfg, start, end


def alignment_fitness(variants: Variants, model: DFG) -> Fitness:
    """Fitness of ``model`` on the log given by its ``variants`` (gates are the caller's job)."""
    import pm4py
    from pm4py.objects.log.obj import Event, EventLog, Trace

    if not variants:
        raise ValueError("no variants")
    dfg, start, end = to_pm4py(model)
    order = sorted(variants)                 # independent of the order of the log
    log = EventLog([Trace([Event({"concept:name": a}) for a in v]) for v in order])
    t0 = time.perf_counter()
    aligned = pm4py.conformance_diagnostics_alignments(log, dfg, start, end, multi_processing=False)
    seconds = time.perf_counter() - t0
    if len(aligned) != len(order):
        raise RuntimeError("pm4py returned a different number of alignments")
    cost = bwc = 0
    trace_fit = Fraction(0)
    n_traces = 0
    for v, a in zip(order, aligned):
        if a is None or a.get("cost") is None or a.get("bwc") in (None, 0):
            raise RuntimeError(f"no alignment for a variant of length {len(v)}")
        c, b, n = int(a["cost"]), int(a["bwc"]), variants[v]
        if not 0 <= c <= b:
            raise RuntimeError(f"alignment cost {c} outside [0, bwc={b}]")
        cost += n * c
        bwc += n * b
        trace_fit += n * (1 - Fraction(c, b))
        n_traces += n
    trace_fit /= n_traces
    return Fitness(log_fitness=float(1 - Fraction(cost, bwc)), trace_fitness=float(trace_fit), cost=cost, bwc=bwc,
                   trace_fitness_num=trace_fit.numerator, trace_fitness_den=trace_fit.denominator,
                   n_variants=len(order), n_traces=n_traces, pm4py_version=pm4py.__version__,
                   metric_version=METRIC_VERSION, seconds=seconds)
