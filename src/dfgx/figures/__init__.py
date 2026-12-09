"""Figures of the experimental section.

One module per figure, each with ``make(data_dir, out, ...)`` and
a command line (``python -m dfgx.figures.<name> --data DIR --out PATH``):

* :mod:`~dfgx.figures.equal_budget`: Δ fitness and Δ P_ent at equal budgets, with the
  exact tests and Holm's correction of :mod:`dfgx.stats` (``*_stats.csv``);
* :mod:`~dfgx.figures.decomposition`: H → OPT(k_H) → OPT(k*), the knee DFG (``*_components.csv``);
* :mod:`~dfgx.figures.knee_box`: the knee DFGs OPT(k*_3) and OPT(k*_4) against each heuristic (edges,
  weight, fitness; ``*_stats.csv``);
* :mod:`~dfgx.figures.pareto_grid`: the certified fronts of all datasets with the heuristics,
  both knees and both knee windows.

Inputs and their consistency checks: :mod:`~dfgx.figures.inputs`; style:
:mod:`~dfgx.figures.style`. Every figure is a PDF with TrueType fonts and no creation date
(same data, same file) plus a PNG. The figure modules are imported on demand (they need
matplotlib), so ``python -m dfgx.figures.<name>`` runs them directly.
"""
from importlib import import_module

from .inputs import InputError, check, load, load_checked

FIGURES = ("equal_budget", "decomposition", "knee_box", "pareto_grid")


def figure(name: str):
    """The module of a figure: one of :data:`FIGURES`."""
    if name not in FIGURES:
        raise KeyError(name)
    return import_module(f"{__name__}.{name}")


__all__ = ["FIGURES", "InputError", "check", "figure", "load", "load_checked"]
