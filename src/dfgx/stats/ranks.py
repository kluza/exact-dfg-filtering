"""Exact numbers and midranks shared by the tests.

Values are converted to :class:`~fractions.Fraction` without rounding (a float becomes its
exact binary value), so differences, ties and ranks are exact: fitness values from
:mod:`dfgx.quality` are already fractions, and the same model gives the same float precision
from the Entropia cache.
"""
from __future__ import annotations

import math
from fractions import Fraction
from numbers import Rational
from typing import Sequence

Number = int | float | Fraction


def exact(x) -> Fraction:
    """``x`` as an exact fraction; NaN, infinities and booleans are refused."""
    if isinstance(x, bool):
        raise TypeError("a boolean is not a measurement")
    if isinstance(x, (int, Fraction)):
        return Fraction(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError(f"not a finite number: {x!r}")
        return Fraction(x)
    if isinstance(x, Rational):
        return Fraction(x.numerator, x.denominator)
    if hasattr(x, "item"):                                   # numpy scalar
        return exact(x.item())
    raise TypeError(f"not a number: {x!r}")


def midranks(values: Sequence[Fraction]) -> list[Fraction]:
    """Ranks 1..n in ascending order of ``values``; equal values get the mean of their positions."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks: list[Fraction] = [Fraction(0)] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        r = Fraction(i + j + 2, 2)                           # mean of positions i+1 .. j+1
        for t in range(i, j + 1):
            ranks[order[t]] = r
        i = j + 1
    return ranks


def tie_sizes(values: Sequence[Fraction]) -> list[int]:
    """Sizes of the groups of equal values (groups of one included)."""
    counts: dict[Fraction, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return list(counts.values())


def median(values: Sequence[Fraction]) -> Fraction:
    """Exact median (mean of the two middle values for an even count)."""
    if not values:
        raise ValueError("median of no values")
    s = sorted(values)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2
