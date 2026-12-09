"""Quality of filtered DFGs on their logs: variants from XES, gates, alignment fitness.

Library: :mod:`~dfgx.quality.xes` (variants), :mod:`~dfgx.quality.checks` (gates),
:mod:`~dfgx.quality.fitness` (alignments), :mod:`~dfgx.quality.entropia` (entropy-based
precision with Entropia and the dense eigenvalue patch of ``tools/entropia``). Stage support:
:mod:`~dfgx.quality.runner` (subprocess, time limit, cache).
"""
from .checks import GateError, check_log_matches_dfg, check_model, induced_edges
from .fitness import METRIC_VERSION, Fitness, alignment_fitness, to_pm4py
from .runner import current_view, evaluate, load_log, read_rows, run_fitness, run_fitness_many
from .xes import XesReport, read_variants, variants_hash

__all__ = ["Fitness", "GateError", "METRIC_VERSION", "XesReport", "alignment_fitness", "check_log_matches_dfg",
           "check_model", "current_view", "evaluate", "induced_edges", "load_log", "read_rows", "read_variants",
           "run_fitness", "run_fitness_many", "to_pm4py", "variants_hash"]
