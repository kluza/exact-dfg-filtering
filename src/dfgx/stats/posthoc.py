"""Exact Wilcoxon signed-rank test (ties and zeros allowed) and Holm's step-down correction.

Signed-rank test of the paired differences d = x − y:

* zeros are dropped (Wilcoxon's method, ``zero_method="wilcox"`` in SciPy) and counted;
* the |d| of the remaining n pairs get midranks; T+ (T−) is the sum of the ranks of the
  positive (negative) differences;
* the null distribution of T+ is the exact distribution over all 2ⁿ sign assignments of the
  observed ranks (a permutation test on the signs), computed by counting sums of the doubled
  ranks. It is exact with and without ties and for any n; ``method="exact"`` in SciPy assumes
  no ties (SciPy's ``"auto"`` switches to the same permutation test for n ≤ 13);
* p-values are exact fractions: greater = P(T+ ≥ t), less = P(T+ ≤ t), two-sided =
  min(1, 2 min(both)). The reported statistic is min(T+, T−) for the two-sided test and T+
  otherwise, as in SciPy.

With every difference zero (n = 0) the test has no information: p = 1, flagged by ``n = 0``.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Sequence, TypeVar

from .ranks import Number, exact, midranks

ALTERNATIVES = ("two-sided", "greater", "less")
K = TypeVar("K")


@dataclass(frozen=True)
class SignedRankResult:
    n_pairs: int
    n_zero: int
    n: int                       # pairs with a non-zero difference
    t_plus: Fraction
    t_minus: Fraction
    statistic: Fraction
    alternative: str
    p_value: Fraction
    has_ties: bool               # ties among the non-zero |d|

    @property
    def rank_biserial(self) -> Fraction | None:
        """Matched-pairs rank-biserial correlation (T+ − T−) / (T+ + T−) (Kerby 2014)."""
        total = self.t_plus + self.t_minus
        return None if total == 0 else (self.t_plus - self.t_minus) / total


def differences(x: Sequence[Number], y: Sequence[Number] | None = None) -> list[Fraction]:
    if y is None:
        return [exact(a) for a in x]
    if len(x) != len(y):
        raise ValueError("paired samples of different length")
    return [exact(a) - exact(b) for a, b in zip(x, y)]


def null_counts(doubled_ranks: Sequence[int]) -> list[int]:
    """counts[s] = number of sign assignments whose positive doubled ranks sum to s."""
    counts = [1]
    for r in doubled_ranks:
        new = counts + [0] * r
        for s, c in enumerate(counts):
            if c:
                new[s + r] += c
        counts = new
    return counts


def signed_rank(x: Sequence[Number], y: Sequence[Number] | None = None,
                alternative: str = "two-sided") -> SignedRankResult:
    """Exact Wilcoxon signed-rank test of x − y (or of x alone when ``y`` is None)."""
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}")
    d = differences(x, y)
    nonzero = [v for v in d if v != 0]
    n = len(nonzero)
    ranks = midranks([abs(v) for v in nonzero])
    doubled = [int(2 * r) for r in ranks]
    t2 = sum(r for r, v in zip(doubled, nonzero) if v > 0)
    total2 = sum(doubled)
    t_plus, t_minus = Fraction(t2, 2), Fraction(total2 - t2, 2)
    counts = null_counts(doubled)
    size = 2 ** n
    ge = Fraction(sum(counts[t2:]), size)
    le = Fraction(sum(counts[:t2 + 1]), size)
    p = {"greater": ge, "less": le, "two-sided": min(Fraction(1), 2 * min(ge, le))}[alternative]
    stat = min(t_plus, t_minus) if alternative == "two-sided" else t_plus
    return SignedRankResult(len(d), len(d) - n, n, t_plus, t_minus, stat, alternative, p,
                            len(set(ranks)) < n)


def holm(pvalues: Mapping[K, Number] | Sequence[Number]) -> dict[K, Fraction] | list[Fraction]:
    """Holm's step-down adjusted p-values, in the shape of the input.

    p_adj(i) = max over j ≤ i of min(1, (m − j + 1) p_(j)) for the p-values in ascending order
    (equal p-values keep the input order). Rejecting H when p_adj ≤ α is Holm's procedure.
    Exact when the inputs are fractions.
    """
    keyed = isinstance(pvalues, Mapping)
    items = list(pvalues.items()) if keyed else list(enumerate(pvalues))
    m = len(items)
    order = sorted(range(m), key=lambda i: exact(items[i][1]))
    adjusted: list[Fraction] = [Fraction(0)] * m
    running = Fraction(0)
    for pos, i in enumerate(order):
        p = exact(items[i][1])
        if not 0 <= p <= 1:
            raise ValueError(f"not a p-value: {items[i][1]!r}")
        running = max(running, min(Fraction(1), (m - pos) * p))
        adjusted[i] = running
    if keyed:
        return {items[i][0]: adjusted[i] for i in range(m)}
    return adjusted
