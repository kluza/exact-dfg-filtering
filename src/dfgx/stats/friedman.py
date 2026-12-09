"""Friedman test over complete blocks (logs × models), with the usual companions.

* Ranks within a block: 1 = best (highest value by default); equal values get midranks.
* χ²_F = [12 / (N k (k+1)) Σ_j R_j² − 3 N (k+1)] / C with the tie correction
  C = 1 − Σ (t³ − t) / (N k (k² − 1)) over all groups of tied values (as
  ``scipy.stats.friedmanchisquare``); p from χ² with k − 1 degrees of freedom.
* Iman–Davenport F = (N − 1) χ²_F / (N (k − 1) − χ²_F) with (k − 1, (k − 1)(N − 1)) degrees
  of freedom (Demšar 2006 recommends it next to χ²_F for small N).
* Kendall's W = χ²_F / (N (k − 1)) (tie-corrected).
* Nemenyi's critical difference CD = q_α √(k (k+1) / (6 N)), q_α from the studentized range
  distribution divided by √2 (Demšar's table values, e.g. 2.948 for k = 7 at α = 0.05).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

from .ranks import Number, exact, midranks, tie_sizes


@dataclass(frozen=True)
class FriedmanResult:
    n_blocks: int
    k: int
    mean_ranks: tuple[Fraction, ...]         # 1 = best
    statistic: Fraction | None              # χ²_F, tie-corrected; None when every block is all tied
    df: int
    p_value: float | None
    tie_correction: Fraction
    iman_davenport: float | None             # inf when χ²_F = N (k − 1)
    iman_davenport_df: tuple[int, int]
    iman_davenport_p: float | None
    kendall_w: Fraction | None


def block_ranks(block: Sequence[Fraction], higher_is_better: bool = True) -> list[Fraction]:
    return midranks([-v for v in block] if higher_is_better else list(block))


def friedman(blocks: Sequence[Sequence[Number]], higher_is_better: bool = True) -> FriedmanResult:
    """Friedman test on ``blocks`` (one row per block, one column per treatment)."""
    from scipy.stats import chi2, f

    rows = [[exact(v) for v in b] for b in blocks]
    n = len(rows)
    if n < 2:
        raise ValueError("the Friedman test needs at least two blocks")
    k = len(rows[0])
    if k < 2 or any(len(r) != k for r in rows):
        raise ValueError("every block needs the same number (at least two) of treatments")
    sums = [Fraction(0)] * k
    ties = 0
    for r in rows:
        for j, rank in enumerate(block_ranks(r, higher_is_better)):
            sums[j] += rank
        ties += sum(t ** 3 - t for t in tie_sizes(r))
    correction = 1 - Fraction(ties, n * k * (k * k - 1))
    mean_ranks = tuple(s / n for s in sums)
    df1, df2 = k - 1, (k - 1) * (n - 1)
    if correction == 0:
        return FriedmanResult(n, k, mean_ranks, None, df1, None, correction, None, (df1, df2), None, None)
    raw = Fraction(12, n * k * (k + 1)) * sum(s * s for s in sums) - 3 * n * (k + 1)
    stat = raw / correction
    p = float(chi2.sf(float(stat), df1))
    denom = n * (k - 1) - stat
    if denom == 0:
        f_stat, f_p = math.inf, 0.0
    else:
        f_stat = float((n - 1) * stat / denom)
        f_p = float(f.sf(f_stat, df1, df2))
    return FriedmanResult(n, k, mean_ranks, stat, df1, p, correction, f_stat, (df1, df2), f_p,
                          stat / (n * (k - 1)))


def nemenyi_cd(k: int, n_blocks: int, alpha: float = 0.05) -> tuple[float, float]:
    """(q_α, critical difference of mean ranks) of the Nemenyi test for k treatments."""
    import numpy as np
    from scipy.stats import studentized_range

    q = float(studentized_range.ppf(1 - alpha, k, np.inf)) / math.sqrt(2)
    return q, q * math.sqrt(k * (k + 1) / (6 * n_blocks))
