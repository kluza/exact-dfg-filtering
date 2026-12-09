"""The pipeline of the article: configuration, stages, manifests.

``python -m dfgx.pipeline run --mode quick|full [--stages s04_kmin,...] [--force ...]
[--set section.key=value ...]`` runs the stages (and the ones they depend on) in order; a stage
whose manifest is current is skipped. ``python -m dfgx.pipeline status`` shows which stages
are current. Results go to ``results/pipeline/<mode>/<stage>/`` with a ``manifest.json``
each; the caches of long computations to ``results/pipeline/<mode>/cache/`` (front points,
trace variants of the logs, fitness, Entropia, timing runs, hashes of large input files),
each keyed by what its values depend on, so a rerun of a stage reuses them.

Stages, in the order of their numbers: s01 data, s02 facts, s03 heuristics, s04 k_min, s05 fronts
and knees, s06 knee DFGs, s07 equal budgets, s08 fitness, s09 Entropia precision, s10 nesting of
the optima along the fronts, s11 analysis, s12 figure inputs, s13 solve times, s14 tables,
numbers and figures, s15 verify (gates).
"""
from .config import Config, ConfigError, Dataset, load
from .run import Context, StageError, closure, run, stage_status
from .stages import ORDER, STAGES

__all__ = [
           "ORDER",
           "STAGES",
           "Config",
           "ConfigError",
           "Context",
           "Dataset",
           "StageError",
           "closure",
           "load",
           "run",
           "stage_status",
]
