"""One generator per table of the article: a module with ``FILE``, ``LABEL``, ``data(...)`` and
``render(cells)``.

The tables of the minimum and of the frontiers and knees are computed from the DFGs; the runtime
table from the solve times (s13) and the LP bounds (s04); the equal-size and knee tables from the
quality stages (s08, s09, s11).
"""
from . import comparison, equal_size, optima, pareto, runtime

TABLES = {"optima": optima, "runtime": runtime, "equal_size": equal_size, "comparison": comparison,
          "pareto": pareto}

__all__ = ["TABLES", "comparison", "equal_size", "optima", "pareto", "runtime"]
