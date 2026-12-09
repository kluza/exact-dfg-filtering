"""Canonical choice among equally good optima.

When several sound edge sets reach the same optimal weight ``W*`` for a budget ``k``, the
article reports one of them, the *canonical optimum*: among all optima, the one with the
largest total *score*, where every edge has a fixed pseudo-random integer score derived
from its endpoint names. The choice does not depend on the solver, its version, the input
order or ``PYTHONHASHSEED``. :meth:`dfgx.exact.milp.ExactModel.canonical_optimum` finds it
with a second MILP stage; :func:`canonical_among` picks it from an explicit list of optima.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

from ..model import Edge

SCORE_MODULUS = 1 << 20
_SEPARATOR = "␟"   # SYMBOL FOR UNIT SEPARATOR, not expected in activity names


def edge_score(source: str, target: str) -> int:
    """Score of an edge: first 4 bytes of SHA-256("source␟target") mod 2^20, plus 1 (1..2^20)."""
    digest = hashlib.sha256(f"{source}{_SEPARATOR}{target}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % SCORE_MODULUS + 1


def set_score(edges: Iterable[Edge]) -> int:
    return sum(edge_score(e.from_vertex.name, e.to_vertex.name) for e in edges)


def canonical_among(optima: Sequence[Iterable[Edge]]) -> tuple[int, bool]:
    """Index of the optimum with the largest score, and whether that maximum is unique."""
    scores = [set_score(o) for o in optima]
    best = max(scores)
    return scores.index(best), scores.count(best) == 1
