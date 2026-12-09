"""The exact front W*(k): every point certified, optionally kept in a validated cache file.

``W*(k)`` is the largest total weight of a sound spanning sub-DFG with exactly ``k`` edges
(self-loops removed). The front runs over consecutive budgets from ``k_min`` to ``k_to``.
The point at ``k_min`` always comes from :meth:`~dfgx.exact.milp.ExactModel.kmin_lexico`
(fewest edges, then largest weight); the others from
:meth:`~dfgx.exact.milp.ExactModel.fixed_k` with a zero gap, each certified by the dual
bound.

Cache file
----------
JSON lines. The first line is a header: format, hash of the canonical TGF of the loop-free
DFG (:func:`dfgx.io.tgf.model_hash`), its size and total weight, HiGHS version, solver
options, ``dfgx`` version, the hash of the code of :mod:`dfgx.exact` and the machine (every point
has its solve time, which the article reports). Every further line is one certified point, written and flushed
as soon as it is solved, so a long run (BPIC 2015) can be resumed. A cache whose header
differs from the current one in any field is refused (:class:`FrontCacheError`); points are
never taken from a file that does not certify them. The front is checked after loading and
after solving: consecutive budgets, one point per budget, ``W*`` strictly increasing (with
positive weights an optimum at ``k`` plus any further edge is sound, so
``W*(k + 1) >= W*(k) + min weight``).
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from .. import __version__
from ..exact import ExactModel, SolveResult, highs_version, solver_settings
from ..io.tgf import model_hash
from ..model import DFG
from ..provenance import hardware, package_hash

FORMAT = "dfgx-front/1"


class FrontError(ValueError):
    """A front fails validation (gaps, duplicates, W* not increasing, uncertified point)."""


class FrontCacheError(FrontError):
    """A cache file cannot be used for this DFG and solver (header mismatch, damaged line)."""


@dataclass(frozen=True)
class FrontPoint:
    k: int
    W: int
    source: str                 # "kmin_lexico" or "fixed_k"
    dual_bound: float
    certified: bool
    time_build: float
    time_run: float
    node_count: int

    @classmethod
    def from_result(cls, r: SolveResult) -> FrontPoint:
        return cls(k=r.k, W=r.W, source=r.problem, dual_bound=float(r.dual_bound), certified=r.certified,
                   time_build=float(r.time_build), time_run=float(r.time_run), node_count=int(r.node_count))


@dataclass(frozen=True)
class Front:
    header: dict
    points: tuple[FrontPoint, ...]

    @property
    def k_min(self) -> int:
        return self.points[0].k

    @property
    def k_to(self) -> int:
        return self.points[-1].k

    @property
    def ks(self) -> tuple[int, ...]:
        return tuple(p.k for p in self.points)

    @property
    def Ws(self) -> tuple[int, ...]:
        return tuple(p.W for p in self.points)

    @property
    def w_full(self) -> int:
        return int(self.header["w_full"])

    def W(self, k: int) -> int:
        if not self.k_min <= k <= self.k_to:
            raise KeyError(f"k={k} outside the front {self.k_min}..{self.k_to}")
        return self.points[k - self.k_min].W

    def coverage(self, k: int) -> Fraction:
        """W*(k) / W_full as an exact fraction."""
        return Fraction(self.W(k), self.w_full)

    def window(self, k_max: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Budgets and W* of the window [k_min, k_max]; the front must reach k_max."""
        if k_max > self.k_to:
            raise FrontError(f"window end {k_max} beyond the front (k_to={self.k_to})")
        n = k_max - self.k_min + 1
        return self.ks[:max(n, 0)], self.Ws[:max(n, 0)]


def front_header(model: ExactModel) -> dict:
    """The header that a cache for ``model`` and the current solver settings must have."""
    return {"format": FORMAT, "model_hash": model_hash(DFG(model.vertices, model.edges)),
            "n_vertices": model.n, "n_edges": model.m, "w_full": model.w_full,
            "min_weight": int(min(e.weight for e in model.edges)), "highs_version": highs_version(),
            "solver": dict(solver_settings(), mip_rel_gap=0.0, mip_abs_gap=0.0, tighten=model.tighten),
            "dfgx_version": __version__, "exact_code": package_hash("exact"), "machine": hardware()}


def validate(points: list[FrontPoint] | tuple[FrontPoint, ...], header: dict) -> None:
    """Raise :class:`FrontError` unless the points form a certified front."""
    if not points:
        raise FrontError("empty front")
    if points[0].source != "kmin_lexico":
        raise FrontError("the first point must come from kmin_lexico")
    strict = header["min_weight"] > 0
    for p in points:
        if not p.certified:
            raise FrontError(f"point k={p.k} is not certified")
        if p.source not in ("kmin_lexico", "fixed_k"):
            raise FrontError(f"point k={p.k} has unknown source {p.source!r}")
    for a, b in zip(points, points[1:]):
        if b.k != a.k + 1:
            raise FrontError(f"budgets not consecutive: {a.k} then {b.k}")
        if b.W < a.W or (strict and b.W == a.W):
            raise FrontError(f"W* not {'strictly ' if strict else ''}increasing: W*({a.k})={a.W}, W*({b.k})={b.W}")
    if points[-1].k > header["n_edges"]:
        raise FrontError(f"front beyond |E|={header['n_edges']}")


def read_cache(path: str | os.PathLike, header: dict) -> list[FrontPoint]:
    """Points of a cache file whose header equals ``header``; refuses any other file."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise FrontCacheError(f"{path}: empty file")
    try:
        found = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise FrontCacheError(f"{path}: damaged header ({exc})") from None
    if found != header:
        diff = sorted(k for k in set(found) | set(header) if found.get(k) != header.get(k))
        details = "; ".join(f"{k}: cache {found.get(k)!r}, now {header.get(k)!r}" for k in diff)
        raise FrontCacheError(f"{path}: header does not match ({details}); delete the file to recompute")
    points: dict[int, FrontPoint] = {}
    for no, line in enumerate(lines[1:], start=2):
        try:
            p = FrontPoint(**json.loads(line))
        except (json.JSONDecodeError, TypeError) as exc:
            raise FrontCacheError(f"{path}, line {no}: damaged point ({exc})") from None
        if p.k in points:
            raise FrontCacheError(f"{path}, line {no}: second point for k={p.k}")
        points[p.k] = p
    pts = [points[k] for k in sorted(points)]
    if pts:
        try:
            validate(pts, header)
        except FrontError as exc:
            raise FrontCacheError(f"{path}: {exc}") from None
    return pts


def _append(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def compute_front(model: ExactModel, k_to: int, *, cache: str | os.PathLike | None = None,
                  time_limit: float | None = None,
                  progress: Callable[[FrontPoint], None] | None = None) -> Front:
    """Certified front of ``model`` from ``k_min`` to ``k_to`` (capped at |E|).

    With ``cache``, points already in the file are reused (after checking the header and the
    points) and new points are appended one by one. ``time_limit`` applies to each solve; a
    point that is not certified within it raises :class:`~dfgx.exact.milp.SolverError`.
    """
    header = front_header(model)
    path = Path(cache) if cache is not None else None
    points: list[FrontPoint] = []
    if path is not None and path.exists():
        points = read_cache(path, header)
    elif path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _append(path, header)

    def add(p: FrontPoint) -> None:
        points.append(p)
        if path is not None:
            _append(path, asdict(p))
        if progress is not None:
            progress(p)

    if not points:
        add(FrontPoint.from_result(model.kmin_lexico(time_limit=time_limit)))
    k_to = min(int(k_to), model.m)
    if k_to < points[0].k:
        raise FrontError(f"k_to={k_to} below k_min={points[0].k}")
    for k in range(points[-1].k + 1, k_to + 1):
        add(FrontPoint.from_result(model.fixed_k(k, time_limit=time_limit)))
    validate(points, header)
    return Front(header=header, points=tuple(p for p in points if p.k <= k_to))
