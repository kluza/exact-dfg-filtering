"""Bootstrap over logs for paired comparisons (the pairs of a log are drawn together).

* Resamples: ``n_boot`` draws of n log indices with replacement from NumPy's legacy
  ``RandomState(seed)``, whose stream NumPy keeps fixed across versions (NEP 19), so the same
  seed gives the same intervals on any machine.
* Interval: percentile bootstrap, the (1 − level)/2 and (1 + level)/2 quantiles of the
  resampled statistics (``numpy.quantile``, linear interpolation).
* Statistics: the median of x − y and the matched-pairs rank-biserial correlation. For the
  latter the distinct |d| are numbered once in exact arithmetic, so ties in a resample are
  exact; a resample in which every difference is zero has no correlation and is counted in
  ``n_undefined`` instead of entering the interval.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .posthoc import differences
from .ranks import Number, median

N_BOOT = 10_000
SEED = 42
LEVEL = 0.95
METHOD = "percentile; logs resampled with replacement, pairs kept together; numpy RandomState(seed)"


@dataclass(frozen=True)
class Interval:
    estimate: float | None
    low: float | None
    high: float | None
    level: float
    n_boot: int
    n_undefined: int
    seed: int


def bootstrap_indices(n: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    if n < 1 or n_boot < 1:
        raise ValueError("need at least one log and one resample")
    return np.random.RandomState(seed).randint(0, n, size=(n_boot, n))


def percentile_interval(values: np.ndarray, level: float = LEVEL) -> tuple[float, float]:
    lo, hi = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def _rank_biserial_rows(keys: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Rank-biserial correlation of every row (NaN when a row has only zero differences).

    ``keys``: 0 for a zero difference, otherwise the position of |d| among the distinct
    non-zero |d| (1, 2, ...). Zeros take the lowest ranks of a row, so subtracting their
    number from the midranks gives the ranks among the non-zero differences.
    """
    from scipy.stats import rankdata

    ranks = rankdata(keys, axis=1, method="average") - (keys == 0).sum(axis=1, keepdims=True)
    t_plus = np.where(signs > 0, ranks, 0).sum(axis=1)
    t_minus = np.where(signs < 0, ranks, 0).sum(axis=1)
    total = t_plus + t_minus
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, (t_plus - t_minus) / total, np.nan)


def paired_bootstrap(x: Sequence[Number], y: Sequence[Number], n_boot: int = N_BOOT, seed: int = SEED,
                     level: float = LEVEL) -> dict[str, Interval]:
    """Percentile intervals for the median difference and the rank-biserial correlation of x − y."""
    from .posthoc import signed_rank

    d = differences(x, y)
    n = len(d)
    idx = bootstrap_indices(n, n_boot, seed)
    d_float = np.array([float(v) for v in d])
    distinct = sorted({abs(v) for v in d if v != 0})
    position = {v: i + 1 for i, v in enumerate(distinct)}
    keys = np.array([0 if v == 0 else position[abs(v)] for v in d])
    signs = np.array([(v > 0) - (v < 0) for v in d])

    medians = np.median(d_float[idx], axis=1)
    lo, hi = percentile_interval(medians, level)
    out = {"median_difference": Interval(float(median(d)), lo, hi, level, n_boot, 0, seed)}

    r = _rank_biserial_rows(keys[idx], signs[idx])
    ok = ~np.isnan(r)
    est = signed_rank(x, y).rank_biserial
    if ok.any():
        lo, hi = percentile_interval(r[ok], level)
    else:
        lo = hi = None
    out["rank_biserial"] = Interval(None if est is None else float(est), lo, hi, level, n_boot,
                                    int((~ok).sum()), seed)
    return out
