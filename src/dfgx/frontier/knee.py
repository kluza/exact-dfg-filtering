"""Knee detectors for an increasing front W*(k) on a window [k_min, k_max].

All detectors take the budgets ``ks`` (consecutive integers) and the optima ``Ws`` of one
window and return the budget of the knee, or ``None`` when the window has no knee (fewer
than 3 points, or the detector's own criterion fails). Ties go to the smallest budget.

* :func:`kneedle` (main): the simplified Kneedle of the article. Both axes are normalised
  to [0, 1] over the window; the knee maximises the difference ``W~ - k~`` above the chord.
  Computed exactly (fractions), so ties are real ties. On a concave front it is the last
  budget whose gain ``W*(k) - W*(k-1)`` exceeds the mean gain of the window
  (:func:`mean_gain_rule`).
* :func:`kneedle_s`: Kneedle of Satopää et al. (2011) with sensitivity ``S``: a local
  maximum of the difference curve is a knee when the curve then drops below
  ``max - S * mean spacing`` before the next local maximum.
* :func:`l_method`: L-method of Salvador and Chan (2004): two least-squares lines on the
  points ``1..c`` and ``c+1..n``, minimising the size-weighted RMSE; the knee is point ``c``
  (the original form with disjoint parts; a variant sharing point ``c`` gives other knees).
* :func:`marginal_gain`: the last budget before the gain per edge, in percent of
  ``W_full``, first drops below a threshold; ``None`` if it never does in the window.
* :func:`max_curvature`: the interior point of largest curvature
  ``|y''| / (1 + y'^2)^(3/2)`` of the normalised curve (three-point differences).

:func:`knee_bisection` finds the knee of :func:`kneedle` from a few values of ``W*`` instead of the
whole window, by bisection over the gains; it is exact when the gains do not increase on the window.

In every detector, a window with fewer than 3 points gives no knee.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction

import numpy as np

MIN_POINTS = 3


def _check(ks: Sequence[int], Ws: Sequence[int]) -> bool:
    """True if the window is large enough for a knee; raises on malformed input."""
    if len(ks) != len(Ws):
        raise ValueError("ks and Ws differ in length")
    if any(b <= a for a, b in zip(ks, ks[1:])):
        raise ValueError("budgets must increase strictly")
    if any(b < a for a, b in zip(Ws, Ws[1:])):
        raise ValueError("W* must not decrease")
    return len(ks) >= MIN_POINTS and Ws[-1] > Ws[0]


def _difference(ks: Sequence[int], Ws: Sequence[int]) -> list[Fraction]:
    k0, kn, w0, wn = ks[0], ks[-1], Ws[0], Ws[-1]
    return [Fraction(w - w0, wn - w0) - Fraction(k - k0, kn - k0) for k, w in zip(ks, Ws)]


def kneedle(ks: Sequence[int], Ws: Sequence[int]) -> int | None:
    """Simplified Kneedle: argmax of ``W~ - k~``; ``None`` if no point lies above the chord."""
    if not _check(ks, Ws):
        return None
    d = _difference(ks, Ws)
    best = max(d)
    return ks[d.index(best)] if best > 0 else None


def mean_gain_rule(ks: Sequence[int], Ws: Sequence[int]) -> int | None:
    """Last budget whose gain ``W*(k) - W*(k-1)`` exceeds the mean gain of the window.

    The difference above the chord grows exactly while the gain exceeds the mean gain, so on a
    concave front (gains non-increasing) this is :func:`kneedle`, ties included; it checks the
    reading of the knee given in the article.
    """
    if not _check(ks, Ws):
        return None
    mean = Fraction(Ws[-1] - Ws[0], ks[-1] - ks[0])
    last = None
    for (k0, w0), (k1, w1) in zip(zip(ks, Ws), zip(ks[1:], Ws[1:])):
        if Fraction(w1 - w0, k1 - k0) > mean:
            last = k1
    return last


def knee_bisection(w: Callable[[int], int], k_lo: int, k_hi: int) -> tuple[int | None, list[int]]:
    """Knee of the window ``[k_lo, k_hi]`` from a few values of ``W*``: (knee, budgets evaluated, in order).

    The mean gain of the window needs ``W*(k_lo)`` and ``W*(k_hi)`` only, and the difference above
    the chord grows exactly while the gain ``W*(k) - W*(k-1)`` exceeds it (:func:`mean_gain_rule`).
    If the gains do not increase on the window (a concave front), they exceed the mean gain on a
    first run of budgets, and the knee of :func:`kneedle` is the last budget of that run; a bisection
    over the gains finds it with about ``2 + 2 log2(k_hi - k_lo)`` values of ``W*``, each a
    fixed-budget solve. On a front that is not concave the result can be another budget where the
    gain crosses the mean gain; where the whole front is known, compare with :func:`kneedle`.
    ``w`` is called at most once per budget. Like :func:`kneedle`, it gives ``None`` for fewer than 3
    budgets or when no budget lies above the chord, and never a window end.
    """
    if k_hi - k_lo + 1 < MIN_POINTS:
        return None, []
    values: dict[int, int] = {}

    def W(k: int) -> int:
        if k not in values:
            values[k] = int(w(k))
        return values[k]

    w_lo, w_hi = W(k_lo), W(k_hi)
    if w_hi < w_lo:
        raise ValueError("W* must not decrease")
    if w_hi == w_lo:
        return None, list(values)
    mean = Fraction(w_hi - w_lo, k_hi - k_lo)
    lo, hi, best = k_lo + 1, k_hi - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        if W(mid) - W(mid - 1) > mean:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best, list(values)


def concavity_violations(ks: Sequence[int], Ws: Sequence[int]) -> list[int]:
    """Budgets ``k`` whose gain exceeds the gain before them: ``W*(k) - W*(k-1) > W*(k-1) - W*(k-2)``.

    The front need not be concave (BPIC 2017 at k = 32). Where it is not, :func:`kneedle`
    and :func:`mean_gain_rule` may differ; the report lists these budgets.
    """
    _check(ks, Ws)
    gains = [Fraction(b - a, kb - ka) for (ka, a), (kb, b) in zip(zip(ks, Ws), zip(ks[1:], Ws[1:]))]
    return [ks[i + 2] for i in range(len(gains) - 1) if gains[i + 1] > gains[i]]


def kneedle_s(ks: Sequence[int], Ws: Sequence[int], S: str | int | Fraction = 1) -> int | None:
    """Kneedle with sensitivity ``S`` (Satopää et al. 2011, offline, no smoothing): first knee."""
    if not _check(ks, Ws):
        return None
    S = Fraction(S)
    d = _difference(ks, Ws)
    n = len(d)
    spacing = Fraction(1, n - 1)                   # mean spacing of the normalised budgets
    local_max = [i for i in range(1, n - 1) if d[i - 1] < d[i] >= d[i + 1]]
    for idx, i in enumerate(local_max):
        threshold = d[i] - S * spacing
        stop = local_max[idx + 1] if idx + 1 < len(local_max) else n
        if any(d[j] < threshold for j in range(i + 1, stop)):
            return ks[i]
    return None


def l_method(ks: Sequence[int], Ws: Sequence[int]) -> int | None:
    """L-method: best split into two least-squares lines (each at least 2 points)."""
    if not _check(ks, Ws) or len(ks) < 4:
        return None
    x = np.asarray(ks, dtype=float)
    y = np.asarray(Ws, dtype=float)
    n = len(x)

    def rmse(xs: np.ndarray, ys: np.ndarray) -> float:
        coef = np.polyfit(xs, ys, 1)
        return float(np.sqrt(np.mean((ys - np.polyval(coef, xs)) ** 2)))

    best, best_c = None, None
    for c in range(2, n - 1):                      # left: points 0..c-1, right: c..n-1
        err = c / n * rmse(x[:c], y[:c]) + (n - c) / n * rmse(x[c:], y[c:])
        # on a tie the later split wins: a point on both lines (an exact bend) ends the left line
        if best is None or err <= best + 1e-12 * max(1.0, best):
            best, best_c = err, c
    return int(ks[best_c - 1])


def marginal_gain(ks: Sequence[int], Ws: Sequence[int], w_full: int,
                  threshold_pct: str | int | Fraction = 2) -> int | None:
    """Last budget before the gain per edge (percent of ``w_full``) first drops below the threshold."""
    if not _check(ks, Ws):
        return None
    thr = Fraction(threshold_pct)
    for i in range(1, len(ks)):
        gain = Fraction(100 * (Ws[i] - Ws[i - 1]), (ks[i] - ks[i - 1]) * w_full)
        if gain < thr:
            return ks[i - 1]
    return None


def max_curvature(ks: Sequence[int], Ws: Sequence[int]) -> int | None:
    """Interior point of largest discrete curvature of the normalised curve.

    Three-point differences at each interior point ``i`` (exact for uneven spacing):
    ``y'`` is the slope between the neighbours, ``y''`` the change of the one-sided slopes
    divided by half the distance between the neighbours. A bend between two straight pieces
    is found at the bend itself (``numpy.gradient`` applied twice would smear it over the
    next points).
    """
    if not _check(ks, Ws):
        return None
    x = (np.asarray(ks, dtype=float) - ks[0]) / (ks[-1] - ks[0])
    y = (np.asarray(Ws, dtype=float) - Ws[0]) / (Ws[-1] - Ws[0])
    left = (y[1:-1] - y[:-2]) / (x[1:-1] - x[:-2])
    right = (y[2:] - y[1:-1]) / (x[2:] - x[1:-1])
    dy = (y[2:] - y[:-2]) / (x[2:] - x[:-2])
    d2y = (right - left) / ((x[2:] - x[:-2]) / 2)
    curvature = np.abs(d2y) / (1 + dy ** 2) ** 1.5
    return int(ks[1 + int(np.argmax(curvature))])


DETECTORS = {"kneedle": kneedle, "kneedle_s": kneedle_s, "l_method": l_method,
             "marginal_gain": marginal_gain, "max_curvature": max_curvature}
