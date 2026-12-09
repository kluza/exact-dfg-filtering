"""Exact MILP models for sound sub-DFGs, solved with HiGHS (``highspy``).

A *sub-DFG* keeps all vertices of a DFG and a subset ``S`` of its edges; it is *sound* when
every vertex is reachable from the start and can reach the end. Self-loops never affect
soundness and are dropped. :class:`ExactModel` answers:

* :meth:`~ExactModel.kmin_lexico`: the fewest edges ``k_min`` and, among those, the largest
  total weight ``W`` (objective Λ, one solve);
* :meth:`~ExactModel.fixed_k`: the largest ``W*(k)`` with exactly ``k`` edges;
* :meth:`~ExactModel.enumerate_optima`: all edge sets reaching ``W*(k)`` (with limits);
* :meth:`~ExactModel.canonical_optimum`: the canonical one among them, by a
  second MILP stage;
* :meth:`~ExactModel.reported_optimum`: the model reported at budget ``k`` and the number of
  optima: enumeration when there are few optima, the second stage otherwise.

Formulation (two single-commodity flows)
----------------------------------------
Variables: ``x_e`` binary (edge kept), ``f_e`` and ``g_e`` continuous in ``[0, n-1]``.

* ``f`` sends ``n-1`` units from the start, one to every other vertex (reachability);
* ``g`` sends one unit from every vertex except the end into the end (co-reachability);
* ``f_e <= (n-1) x_e`` and ``g_e <= (n-1) x_e``.

Optional degree cuts (``tighten=True``): every vertex except the end keeps an outgoing
edge, every vertex except the start an incoming one. They hold for every sound sub-DFG.

Objective Λ for ``k_min``: minimise ``Σ (Λ - w_e) x_e`` with ``Λ = W_full + 1``, so one edge
less always outweighs any weight. It is exact only with a zero gap.

Guarantees
----------
Edges and vertices are sorted by name, so the model and the solution do not depend on the
input order or the hash seed (HiGHS runs with ``threads=1`` and a fixed seed). After every
solve the integer part of the solution is rounded and checked (integrality within 1e-6),
the kept edges are checked for soundness by breadth-first search, the objective is
recomputed from the rounded solution and compared with the solver's, and, with a zero gap,
the result is *certified*: all data are integers, so a solution less than 1 away from the
solver's dual bound is optimal. An uncertified result raises :class:`SolverError`; a budget
without any sound sub-DFG raises :class:`InfeasibleError`. A positive gap is accepted only
for timing runs (``certify=False``) and is reported in the result.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import highspy
import numpy as np

from ..model import DFG, Edge, Vertex, kotlin_string_key
from ..soundness import check_sound
from .optimum_choice import canonical_among, edge_score, set_score

_SETTINGS = {"threads": 1, "random_seed": 0}


def configure_solver(threads: int = 1, random_seed: int = 0) -> None:
    """Solver settings for this process (HiGHS keeps one global thread pool per process)."""
    _SETTINGS.update(threads=int(threads), random_seed=int(random_seed))


def solver_settings() -> dict:
    """The process-wide settings of :func:`configure_solver` (threads, random seed)."""
    return dict(_SETTINGS)


def highs_version() -> str:
    return highspy.Highs().version()


class SolverError(RuntimeError):
    """A solve did not end with a certified optimal solution, or its solution failed a check."""


class TimeLimitError(SolverError):
    """The time limit of a solve was reached before optimality (timing runs record it as censored)."""


class InfeasibleError(SolverError):
    """No sound sub-DFG satisfies the constraints (e.g. a budget below ``k_min``)."""


@dataclass(frozen=True)
class SolveResult:
    problem: str                       # "kmin_lexico", "fixed_k" or "canonical"
    k: int
    W: int
    edges: tuple[Edge, ...]            # kept edges, in model order (sorted by source, then target name)
    vertices: tuple[Vertex, ...]
    objective: float                   # recomputed from the rounded solution
    dual_bound: float
    mip_gap: float
    certified: bool
    gap_setting: float
    time_build: float                  # seconds to pass the model to HiGHS
    time_run: float                    # seconds of Highs.run()
    node_count: int
    highs_version: str
    options: dict = field(default_factory=dict)
    score: int | None = None           # canonical stage: total edge score
    unique: bool | None = None         # canonical stage: no other optimum has this score (if checked)
    w_loss: int | None = None          # timing mode: reference W minus W (if a reference was given)

    def as_dfg(self) -> DFG:
        return DFG(self.vertices, self.edges)


@dataclass(frozen=True)
class Enumeration:
    k: int
    W: int
    optima: tuple[tuple[Edge, ...], ...]   # in the order found; edges in model order
    complete: bool                          # True: proven that no further optimum exists
    stopped: str | None                     # why the search stopped early (cap, time limit, status)
    time_run: float

    @property
    def n_optima(self) -> int:
        """Number of optima found: exact if ``complete``, otherwise a lower bound."""
        return len(self.optima)


@dataclass(frozen=True)
class ReportedOptimum:
    """The model reported at budget ``k`` (the canonical optimum) and the number of optima."""
    k: int
    W: int
    edges: tuple[Edge, ...]            # in model order
    vertices: tuple[Vertex, ...]
    score: int                         # total edge score (optimum_choice)
    n_optima: int                      # exact if optima_complete, otherwise a lower bound
    optima_complete: bool
    route: str                         # "enumeration" or "second_stage"
    unique: bool | None                # no other optimum has the same score (None: not checked)
    w_star_solve: SolveResult          # the certified solve that gave W*(k)
    enumeration: Enumeration
    second_stage: SolveResult | None
    time_total: float                  # seconds, all solves of this call

    def as_dfg(self) -> DFG:
        return DFG(self.vertices, self.edges)


def _csc(rows: list[int], cols: list[int], vals: list[float], n_cols: int):
    rows_a, cols_a, vals_a = np.asarray(rows), np.asarray(cols), np.asarray(vals, dtype=float)
    order = np.lexsort((rows_a, cols_a))
    start = np.zeros(n_cols + 1, dtype=np.int32)
    np.add.at(start, cols_a + 1, 1)
    return np.cumsum(start).astype(np.int32), rows_a[order].astype(np.int32), vals_a[order]


class ExactModel:
    """The two-flow model of one DFG; build once, solve for several budgets."""

    def __init__(self, dfg: DFG, *, tighten: bool = True, source_name: str | None = None,
                 sink_name: str | None = None):
        graph = dfg.without_self_loops().distinct_edges()
        keys = [(e.from_vertex.name, e.to_vertex.name) for e in graph.edges]
        if len(set(keys)) != len(keys):
            raise ValueError("an edge occurs with two different weights")
        self.source, self.sink = check_sound(graph, source_name, sink_name, what="input DFG")
        self.vertices = tuple(sorted(graph.vertices, key=lambda v: kotlin_string_key(v.name)))
        self.edges = tuple(sorted(graph.edges, key=lambda e: (kotlin_string_key(e.from_vertex.name),
                                                               kotlin_string_key(e.to_vertex.name))))
        self.tighten = tighten
        self.n, self.m = len(self.vertices), len(self.edges)
        self.weights = np.array([e.weight for e in self.edges], dtype=float)
        self.scores = np.array([edge_score(e.from_vertex.name, e.to_vertex.name) for e in self.edges],
                               dtype=float)
        self.w_full = int(sum(e.weight for e in self.edges))
        self._build()

    # --- model -----------------------------------------------------------------------
    def _build(self) -> None:
        n, m = self.n, self.m
        index = {v: i for i, v in enumerate(self.vertices)}
        out_e = [[] for _ in range(n)]
        in_e = [[] for _ in range(n)]
        for j, e in enumerate(self.edges):
            out_e[index[e.from_vertex]].append(j)
            in_e[index[e.to_vertex]].append(j)
        rows, cols, vals, lo, hi = [], [], [], [], []

        def row(entries, lower, upper):
            r = len(lo)
            for c, v in entries:
                rows.append(r)
                cols.append(c)
                vals.append(v)
            lo.append(lower)
            hi.append(upper)

        cap = float(n - 1)
        inf = highspy.kHighsInf
        for j in range(m):
            row([(m + j, 1.0), (j, -cap)], -inf, 0.0)          # f_e <= (n-1) x_e
            row([(2 * m + j, 1.0), (j, -cap)], -inf, 0.0)      # g_e <= (n-1) x_e
        s, t = index[self.source], index[self.sink]
        for i in range(n):                                     # f: n-1 units out of the start
            d = cap if i == s else -1.0
            row([(m + j, 1.0) for j in out_e[i]] + [(m + j, -1.0) for j in in_e[i]], d, d)
        for i in range(n):                                     # g: one unit from each vertex into the end
            d = -cap if i == t else 1.0
            row([(2 * m + j, 1.0) for j in out_e[i]] + [(2 * m + j, -1.0) for j in in_e[i]], d, d)
        if self.tighten:
            for i in range(n):
                if i != t:
                    row([(j, 1.0) for j in out_e[i]], 1.0, inf)
                if i != s:
                    row([(j, 1.0) for j in in_e[i]], 1.0, inf)
        self._card_row = len(lo)
        row([(j, 1.0) for j in range(m)], 0.0, float(m))       # Σ x, bounds set per problem
        self._rows = (rows, cols, vals)
        self._row_lo, self._row_hi = np.array(lo), np.array(hi)

    def _highs(self, cost: np.ndarray, sense: str, k: int | None, gap: float,
               time_limit: float | None, extra_rows=()) -> tuple[highspy.Highs, float]:
        """A fresh HiGHS instance with the model; ``extra_rows``: (coefficients over x, lo, hi)."""
        n, m = self.n, self.m
        rows, cols, vals = (list(a) for a in self._rows)
        lo, hi = list(self._row_lo), list(self._row_hi)
        if k is not None:
            lo[self._card_row] = hi[self._card_row] = float(k)
        for coef, r_lo, r_hi in extra_rows:
            r = len(lo)
            for j in np.flatnonzero(coef):
                rows.append(r)
                cols.append(int(j))
                vals.append(float(coef[j]))
            lo.append(r_lo)
            hi.append(r_hi)
        t0 = time.perf_counter()
        start, index, value = _csc(rows, cols, vals, 3 * m)
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = 3 * m, len(lo)
        lp.col_cost_ = np.r_[cost, np.zeros(2 * m)]
        lp.col_lower_ = np.zeros(3 * m)
        lp.col_upper_ = np.r_[np.ones(m), np.full(2 * m, float(n - 1))]
        lp.row_lower_ = np.array(lo)
        lp.row_upper_ = np.array(hi)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = start, index, value
        lp.integrality_ = [highspy.HighsVarType.kInteger] * m + [highspy.HighsVarType.kContinuous] * (2 * m)
        lp.sense_ = highspy.ObjSense.kMaximize if sense == "max" else highspy.ObjSense.kMinimize
        h = highspy.Highs()
        for name, value_ in (("output_flag", False), ("threads", _SETTINGS["threads"]),
                             ("random_seed", _SETTINGS["random_seed"]), ("mip_rel_gap", float(gap)),
                             ("mip_abs_gap", 0.0)):
            h.setOptionValue(name, value_)
        if time_limit is not None:
            h.setOptionValue("time_limit", float(time_limit))
        h.passModel(lp)
        return h, time.perf_counter() - t0

    def _options(self, gap: float, time_limit: float | None) -> dict:
        return dict(_SETTINGS, mip_rel_gap=gap, mip_abs_gap=0.0, time_limit=time_limit, tighten=self.tighten)

    # --- one solve and its checks ------------------------------------------------------
    def _run(self, h: highspy.Highs, what: str):
        t0 = time.perf_counter()
        h.run()
        t = time.perf_counter() - t0
        status = h.getModelStatus()
        if status == highspy.HighsModelStatus.kInfeasible:
            raise InfeasibleError(f"{what}: infeasible")
        if status == highspy.HighsModelStatus.kTimeLimit:
            raise TimeLimitError(f"{what}: time limit reached after {t:.1f} s")
        if status != highspy.HighsModelStatus.kOptimal:
            raise SolverError(f"{what}: not solved to optimality ({h.modelStatusToString(status)})")
        return t, h.getInfo()

    def _selection(self, h: highspy.Highs, what: str, cost: np.ndarray):
        """Rounded edge selection, kept edges, and the bound Σ|c_j|·|x_j - round(x_j)| on the
        objective change caused by rounding."""
        x = np.asarray(h.getSolution().col_value[: self.m])
        frac = np.abs(x - np.round(x))
        if np.max(frac, initial=0.0) > 1e-6:
            raise SolverError(f"{what}: solution is not integral")
        sel = np.round(x).astype(bool)
        edges = tuple(e for e, keep in zip(self.edges, sel) if keep)
        try:
            check_sound(DFG(self.vertices, edges), self.source.name, self.sink.name, what=f"{what} solution")
        except ValueError as exc:
            raise SolverError(str(exc)) from None
        return sel, edges, float(np.abs(cost) @ frac)

    @staticmethod
    def _certify(objective: float, solver_objective: float, bound: float, sense: str, what: str,
                 required: bool, rounding: float) -> bool:
        """Check the recomputed objective; True if ``objective`` is provably optimal.

        All data are integers, so an objective less than 1 away from the dual bound is optimal.
        The margin below 1 absorbs floating-point error in the bound and never exceeds 0.5.
        """
        scale = max(abs(objective), 1.0)
        if abs(objective - solver_objective) > rounding + max(1e-9 * scale, 1e-6):
            raise SolverError(f"{what}: recomputed objective {objective} differs from the solver's {solver_objective}")
        slack = (bound - objective) if sense == "max" else (objective - bound)
        certified = slack < 1.0 - min(0.5, max(1e-9 * scale, 1e-6))
        if required and not certified:
            raise SolverError(f"{what}: objective {objective} not certified by dual bound {bound}")
        return certified

    def _result(self, problem, h, sel, edges, rounding, objective, info, t_build, t_run, sense, gap,
                time_limit, certify, score=None, unique=None, reference_w=None) -> SolveResult:
        certified = self._certify(objective, info.objective_function_value, info.mip_dual_bound, sense,
                                  problem, required=certify, rounding=rounding)
        W = int(sum(e.weight for e in edges))
        if reference_w is not None and certified and W != reference_w:
            raise SolverError(f"{problem}: certified W={W} differs from the reference W={reference_w}")
        return SolveResult(problem=problem, k=len(edges), W=W, edges=edges,
                           vertices=self.vertices, objective=objective, dual_bound=info.mip_dual_bound,
                           mip_gap=info.mip_gap, certified=certified, gap_setting=gap, time_build=t_build,
                           time_run=t_run, node_count=int(info.mip_node_count), highs_version=h.version(),
                           options=self._options(gap, time_limit), score=score, unique=unique,
                           w_loss=None if reference_w is None else int(reference_w) - W)

    # --- problems ----------------------------------------------------------------------
    @staticmethod
    def _check_gap(gap: float, certify: bool) -> None:
        if gap < 0:
            raise ValueError("gap must be >= 0")
        if gap > 0 and certify:
            raise ValueError("a positive gap cannot be certified; use certify=False for timing runs")

    def kmin_lexico(self, *, gap: float = 0.0, certify: bool = True, reference_w: int | None = None,
                    time_limit: float | None = None) -> SolveResult:
        """Fewest edges, then largest weight, with the objective Λ.

        Exact only with ``gap=0``: the relative gap applies to ``Λk - W``, not to ``W``, so even
        a small gap can lose weight (see ``w_loss`` in stage s13). A positive gap is a
        timing mode (``certify=False``); ``reference_w`` (the certified W at k_min) then gives
        ``w_loss`` in the result.
        """
        self._check_gap(gap, certify)
        lam = self.w_full + 1
        cost = lam - self.weights
        h, t_build = self._highs(cost, "min", None, gap, time_limit)
        t_run, info = self._run(h, "kmin_lexico")
        sel, edges, rounding = self._selection(h, "kmin_lexico", cost)
        k, W = len(edges), int(sum(e.weight for e in edges))
        return self._result("kmin_lexico", h, sel, edges, rounding, float(lam * k - W), info, t_build, t_run,
                            "min", gap, time_limit, certify=certify, reference_w=reference_w)

    def fixed_k(self, k: int, *, gap: float = 0.0, certify: bool = True, reference_w: int | None = None,
                time_limit: float | None = None) -> SolveResult:
        """Largest weight with exactly ``k`` edges.

        A positive gap is a timing mode and requires ``certify=False``; ``reference_w`` (the
        certified W*(k)) then gives ``w_loss`` in the result.
        """
        self._check_gap(gap, certify)
        if not 1 <= k <= self.m:
            raise InfeasibleError(f"fixed_k: k={k} outside 1..{self.m}")
        h, t_build = self._highs(self.weights, "max", k, gap, time_limit)
        t_run, info = self._run(h, f"fixed_k(k={k})")
        sel, edges, rounding = self._selection(h, f"fixed_k(k={k})", self.weights)
        if len(edges) != k:
            raise SolverError(f"fixed_k(k={k}): the solution has {len(edges)} edges")
        W = int(sum(e.weight for e in edges))
        return self._result("fixed_k", h, sel, edges, rounding, float(W), info, t_build, t_run, "max", gap,
                            time_limit, certify=certify, reference_w=reference_w)

    def canonical_optimum(self, k: int, w_star: int, *, check_unique: bool = False,
                          time_limit: float | None = None) -> SolveResult:
        """Among the edge sets with ``k`` edges and weight ``w_star``, the one with the largest score.

        ``w_star`` must be the certified ``W*(k)``. With ``check_unique=True`` one more solve
        proves that no other optimum has the same score (``unique`` in the result).
        """
        weight_row = (self.weights, float(w_star), highspy.kHighsInf)
        h, t_build = self._highs(self.scores, "max", k, 0.0, time_limit, extra_rows=[weight_row])
        what = f"canonical_optimum(k={k})"
        t_run, info = self._run(h, what)
        sel, edges, rounding = self._selection(h, what, self.scores)
        W = int(sum(e.weight for e in edges))
        if W != w_star or len(edges) != k:
            raise SolverError(f"{what}: {len(edges)} edges of weight {W}, expected {k} edges of weight W*={w_star} "
                              "(W* not optimal?)")
        score = int(round(float(self.scores[sel].sum())))
        unique = None
        if check_unique:
            nogood = sel.astype(float)
            h2, _ = self._highs(self.scores, "max", k, 0.0, time_limit, extra_rows=[
                weight_row, (self.scores, float(score), highspy.kHighsInf), (nogood, -highspy.kHighsInf, k - 1.0)])
            try:
                self._run(h2, what + " uniqueness check")
            except InfeasibleError:
                unique = True
            else:                      # another edge set: it must be an optimum with the same score
                sel2, edges2, _ = self._selection(h2, what + " uniqueness check", self.scores)
                same = (len(edges2) == k and int(sum(e.weight for e in edges2)) == w_star
                        and int(round(float(self.scores[sel2].sum()))) == score and set(edges2) != set(edges))
                if not same:
                    raise SolverError(f"{what}: the uniqueness check returned an edge set that is not another "
                                      "optimum with the same score")
                unique = False
        return self._result("canonical", h, sel, edges, rounding, float(score), info, t_build, t_run, "max", 0.0,
                            time_limit, certify=True, score=score, unique=unique)

    def enumerate_optima(self, k: int, *, cap: int = 10, time_limit: float | None = None,
                         start: SolveResult | None = None) -> Enumeration:
        """Edge sets with ``k`` edges and weight ``W*(k)``, found one by one with no-good cuts.

        Each step re-optimises the weight after excluding the optima found so far (faster here
        than searching for any set of weight ``W*``). ``complete`` is True when a certified
        solve shows that the next best edge set is lighter, or that no other edge set of size
        ``k`` exists. At most ``cap`` optima are listed: the search stops early, with
        ``complete=False`` and ``n_optima = cap``, when it finds one more optimum (so there are
        more than ``cap``; exactly ``cap`` optima still count as complete), or when
        ``time_limit`` (seconds for this call) runs out. A solution heavier than the first
        optimum means that the first one was not optimal: :class:`SolverError`. ``start``: a
        certified :meth:`fixed_k` (or :meth:`kmin_lexico`) result of this model at budget ``k``;
        it saves the first solve.
        """
        if cap < 1:
            raise ValueError("cap must be >= 1")
        what = f"enumerate_optima(k={k})"
        t_start = time.perf_counter()
        h, _ = self._highs(self.weights, "max", k, 0.0, time_limit)
        optima: list[tuple[Edge, ...]] = []
        w_star = None

        def done(complete: bool, stopped: str | None) -> Enumeration:
            return Enumeration(k, w_star, tuple(optima), complete, stopped, time.perf_counter() - t_start)

        def exclude(sel: np.ndarray) -> None:
            idx = np.flatnonzero(sel).astype(np.int32)
            h.addRow(-highspy.kHighsInf, float(len(idx) - 1), len(idx), idx, np.ones(len(idx)))

        if start is not None:
            if start.k != k or not start.certified or start.vertices != self.vertices:
                raise ValueError("start must be a certified result of this model at the same budget")
            kept = set(start.edges)
            optima.append(start.edges)
            w_star = start.W
            exclude(np.array([e in kept for e in self.edges]))
        while True:
            if time_limit is not None:
                remaining = time_limit - (time.perf_counter() - t_start)
                if remaining <= 0:
                    if w_star is None:
                        raise SolverError(f"{what}: time limit before the first optimum")
                    return done(False, "time limit")
                h.setOptionValue("time_limit", float(remaining))
            try:
                _, info = self._run(h, what)
            except InfeasibleError:
                if w_star is None:
                    raise
                return done(True, None)
            except SolverError as exc:
                if w_star is None:
                    raise
                return done(False, str(exc))
            sel, edges, rounding = self._selection(h, what, self.weights)
            W = int(sum(e.weight for e in edges))
            if not self._certify(float(W), info.objective_function_value, info.mip_dual_bound, "max", what,
                                 required=w_star is None, rounding=rounding):
                return done(False, "not certified")
            if w_star is None:
                w_star = W
            elif W < w_star:
                return done(True, None)
            elif W > w_star:
                raise SolverError(f"{what}: an edge set of weight {W} after a certified optimum of weight {w_star}")
            if len(optima) == cap:
                return done(False, f"more than {cap} optima")
            optima.append(edges)
            exclude(sel)

    def reported_optimum(self, k: int, *, max_optima: int = 10, enum_time_limit: float | None = 600.0,
                         check_unique: bool = True, start: SolveResult | None = None,
                         time_limit: float | None = None) -> ReportedOptimum:
        """The model reported at budget ``k``: the canonical optimum, and how many optima exist.

        1. ``W*(k)`` from ``start`` (a certified result at ``k``) or from :meth:`fixed_k`.
        2. :meth:`enumerate_optima` with ``cap=max_optima`` and ``time_limit=enum_time_limit``.
           If it completes, the canonical optimum is picked from the list
           (:func:`~dfgx.exact.optimum_choice.canonical_among`) and ``n_optima`` is exact.
        3. Otherwise the second MILP stage (:meth:`canonical_optimum`) finds it, optionally
           with the uniqueness check, and ``n_optima`` is the number of optima listed (a lower
           bound).

        Both routes give the same model. With few optima the enumeration is faster than the
        second stage and also gives the count; with very many (BPIC 2011, BPIC 2015 above
        ``k_min``) only the second stage finishes. The default time limit leaves a wide
        margin over the longest complete enumeration at ``k_min`` and at the knees of the 13
        logs (BPIC 2015 at ``k_min``, 8 optima). ``enum_time_limit=0`` goes straight
        to the second stage. ``time_limit`` applies to the W* solve and to each second-stage
        solve.
        """
        t0 = time.perf_counter()
        w_solve = start if start is not None else self.fixed_k(k, time_limit=time_limit)
        enum = self.enumerate_optima(k, cap=max_optima, time_limit=enum_time_limit, start=w_solve)
        if enum.complete:
            best, unique = canonical_among(enum.optima)
            edges, second = enum.optima[best], None
            score, route = set_score(edges), "enumeration"
        else:
            second = self.canonical_optimum(k, w_solve.W, check_unique=check_unique, time_limit=time_limit)
            edges, score, unique, route = second.edges, second.score, second.unique, "second_stage"
        return ReportedOptimum(k=k, W=w_solve.W, edges=edges, vertices=self.vertices, score=score,
                               n_optima=enum.n_optima, optima_complete=enum.complete, route=route,
                               unique=unique, w_star_solve=w_solve, enumeration=enum, second_stage=second,
                               time_total=time.perf_counter() - t0)


# --- convenience wrappers ------------------------------------------------------------------
def kmin_lexico(dfg: DFG, **kwargs) -> SolveResult:
    return ExactModel(dfg).kmin_lexico(**kwargs)


def fixed_k(dfg: DFG, k: int, **kwargs) -> SolveResult:
    return ExactModel(dfg).fixed_k(k, **kwargs)


def enumerate_optima(dfg: DFG, k: int, **kwargs) -> Enumeration:
    return ExactModel(dfg).enumerate_optima(k, **kwargs)


def canonical_optimum(dfg: DFG, k: int, w_star: int, **kwargs) -> SolveResult:
    return ExactModel(dfg).canonical_optimum(k, w_star, **kwargs)


def reported_optimum(dfg: DFG, k: int, **kwargs) -> ReportedOptimum:
    return ExactModel(dfg).reported_optimum(k, **kwargs)
