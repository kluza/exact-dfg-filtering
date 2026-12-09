"""Descriptive summaries and effect sizes of paired samples.

The effect size that goes with the signed-rank test is the matched-pairs rank-biserial
correlation r = (T+ − T−) / (T+ + T−) (Kerby 2014), with the zeros dropped as in the test:
r = 1 when x > y on every pair with a difference, −1 when x < y on all of them. Cliff's
delta would compare the two samples as if they were independent.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

from .posthoc import differences, signed_rank
from .ranks import Number, median


@dataclass(frozen=True)
class PairedSummary:
    n: int
    wins: int                    # x better than y
    ties: int
    losses: int
    median_difference: Fraction  # of x − y
    mean_difference: Fraction
    min_difference: Fraction
    max_difference: Fraction


def paired_summary(x: Sequence[Number], y: Sequence[Number], higher_is_better: bool = True) -> PairedSummary:
    """Wins, ties and losses of x against y and the distribution of x − y (exact)."""
    d = differences(x, y)
    if not d:
        raise ValueError("no pairs")
    pos, neg = sum(v > 0 for v in d), sum(v < 0 for v in d)
    wins, losses = (pos, neg) if higher_is_better else (neg, pos)
    return PairedSummary(len(d), wins, len(d) - pos - neg, losses, median(d), sum(d, Fraction(0)) / len(d),
                         min(d), max(d))


def rank_biserial(x: Sequence[Number], y: Sequence[Number]) -> Fraction | None:
    """Matched-pairs rank-biserial correlation of x − y; None when every difference is zero."""
    return signed_rank(x, y).rank_biserial
