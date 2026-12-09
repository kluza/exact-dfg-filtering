"""Tables and numbers of the article, generated from data.

* :mod:`~dfgx.report.fmt`: number formatting in one place (rounding, digit groups, signs,
  percentages, p-values) with parsers for the round-trip check;
* :mod:`~dfgx.report.cells`: table data, the cells that format it, the record of every number;
* :mod:`~dfgx.report.roundtrip`: writing ``.tex`` with its ``.json`` data and the round-trip
  check (gate 7);
* :mod:`~dfgx.report.tables`: one generator per table (``data(...)`` and ``render(cells)``);
* :mod:`~dfgx.report.macros`: ``numbers.tex`` for the running text;
* :mod:`~dfgx.report.datasets`: display names, domains and order of the datasets.
"""
from . import fmt, macros
from .cells import Cells, Record, dumps, loads, lookup
from .roundtrip import RoundTripError, check, problems, render, stray_digits, write
from .tables import TABLES

__all__ = ["Cells", "Record", "RoundTripError", "TABLES", "check", "dumps", "fmt", "loads", "lookup", "macros",
           "problems", "render", "stray_digits", "write"]
