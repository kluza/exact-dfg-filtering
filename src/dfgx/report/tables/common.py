"""Helpers shared by the table generators."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Callable, Sequence

from ..cells import Cells
from ..datasets import DATASETS, GROUP_TITLES
from ..latex import group_row

REF1 = r"\cite{chapelacampa2022efficient}"


def dataset_fields(key: str) -> dict:
    d = DATASETS[key]
    return {"key": key, "label": d.label, "domain": d.domain, "group": d.group}


def label(c: Cells, path: str) -> str:
    """A dataset label (LaTeX-ready, may contain digits, e.g. BPIC 2012) as literal text."""
    return c.lit(c.get(path))


def grouped_body(c: Cells, ncols: int, row_fn: Callable[[Cells, int], str], rows_path: str = "rows") -> list[str]:
    """Body lines with a group heading (synthetic examples, real-life logs) before each group; no
    heading when all rows belong to one group."""
    out, last = [], None
    rows = c.get(rows_path)
    headed = len({r["group"] for r in rows}) > 1
    for i, row in enumerate(rows):
        if headed and row["group"] != last:
            if last is not None:
                out.append(r"\midrule")
            title = GROUP_TITLES[row["group"]].replace("[1]", REF1)
            out.append(group_row(title, ncols))
        last = row["group"]
        out.append(row_fn(c, i))
    return out


def mean(xs: Sequence[Fraction]) -> Fraction:
    return sum(xs, Fraction(0)) / len(xs)


def sd(xs: Sequence[Fraction]) -> float:
    """Sample standard deviation (n − 1)."""
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0


def quantile(xs: Sequence[Fraction], q: Fraction) -> Fraction:
    """Exact quantile with linear interpolation between order statistics (type 7, as numpy's default)."""
    s = sorted(xs)
    h = (len(s) - 1) * Fraction(q)
    lo = math.floor(h)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (h - lo) * (s[hi] - s[lo])


def describe(xs: Sequence[Fraction]) -> dict:
    """Mean, standard deviation, median and quartiles (exact except the standard deviation)."""
    xs = [Fraction(x) for x in xs]
    return {"n": len(xs), "mean": mean(xs), "sd": sd(xs), "median": quantile(xs, Fraction(1, 2)),
            "q1": quantile(xs, Fraction(1, 4)), "q3": quantile(xs, Fraction(3, 4))}


def lp_gap_edges(k_min: int, bound) -> Fraction | None:
    """Gap k_min - z_LP of an LP bound of the minimum-size model, in edges, as an exact fraction of the
    stored bound; a gap within 1e-6 of an integer is that integer (solver tolerance: a bound of
    24.999999999999996 gives 1, a bound 1e-9 above k_min gives 0)."""
    if bound in (None, ""):
        return None
    gap = Fraction(k_min) - Fraction(str(bound))
    near = round(gap)
    return Fraction(near) if abs(gap - near) <= Fraction(1, 10 ** 6) else gap


def lp_gap(k_min: int, bound) -> Fraction | None:
    """Relative gap (k_min - z_LP) / k_min of an LP bound of the minimum-size model, as an exact
    fraction of the stored bound; 0 when the bound is within 1e-6 of k_min (solver tolerance)."""
    if bound in (None, ""):
        return None
    gap = Fraction(k_min) - Fraction(str(bound))
    return gap / k_min if gap > Fraction(1, 10 ** 6) else Fraction(0)
