"""Solver diagnostics of the minimum-size model, outside :mod:`dfgx.exact`.

The code of :mod:`dfgx.exact` keys the solve times of stage s13 (a change there measures every
configuration again), so these two additions use :class:`~dfgx.exact.ExactModel` from here:

* :func:`min_size`: the first stage of the two-stage alternative to the objective Λ: the fewest
  edges, objective ``Σ x_e`` with the constraints of the two-flow model (with or without the
  degree cuts). The second stage is the fixed-budget model at ``k_min``. Certified like the
  other problems (integer objective, gap 0).
* :func:`lp_bound`: the optimum of the LP relaxation of the same model (``x_e`` continuous in
  ``[0, 1]``), a lower bound on ``k_min``; with the degree cuts every vertex except the end
  has an outgoing edge, so the bound is at least ``|V| - 1``.
"""
from __future__ import annotations

import time

import highspy
import numpy as np

from .exact import ExactModel, SolverError
from .exact.milp import SolveResult


def min_size(model: ExactModel, *, gap: float = 0.0, certify: bool = True, reference_k: int | None = None,
             time_limit: float | None = None) -> SolveResult:
    """Fewest edges of a sound sub-DFG (objective ``Σ x_e``); ``W`` is that of the solution found,
    not the largest at ``k_min``. ``reference_k`` (k_min of s04) is checked when certified."""
    model._check_gap(gap, certify)
    cost = np.ones(model.m)
    h, t_build = model._highs(cost, "min", None, gap, time_limit)
    t_run, info = model._run(h, "min_size")
    sel, edges, rounding = model._selection(h, "min_size", cost)
    res = model._result("min_size", h, sel, edges, rounding, float(len(edges)), info, t_build, t_run, "min", gap,
                        time_limit, certify=certify)
    if reference_k is not None and res.certified and res.k != reference_k:
        raise SolverError(f"min_size: certified k = {res.k}, s04 has k_min = {reference_k}")
    return res


def lp_bound(model: ExactModel) -> dict:
    """LP relaxation of the minimum-size model: its optimum (a lower bound on ``k_min``), the
    simplex iterations and the solve time."""
    m = model.m
    h, t_build = model._highs(np.ones(m), "min", None, 0.0, None)
    h.changeColsIntegrality(m, np.arange(m, dtype=np.int32), np.array([highspy.HighsVarType.kContinuous] * m))
    t0 = time.perf_counter()
    h.run()
    t = time.perf_counter() - t0
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        raise SolverError(f"lp_bound: {h.modelStatusToString(status)}")
    info = h.getInfo()
    return {"lp_bound": float(info.objective_function_value), "iterations": int(info.simplex_iteration_count),
            "time_build": t_build, "time_run": t, "cuts": model.tighten, "n_vertices": model.n, "n_edges": m}
