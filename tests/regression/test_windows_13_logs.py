"""The knee windows and the end of the front on the 13 logs.

Golden data ``data/log_sizes.csv`` (see ``data/README.md``): |V|, |E|, k_min and the largest
heuristic model of [1] per log, from sources older than ``dfgx.frontier``.
"""
import csv
from collections import defaultdict
from pathlib import Path

import pytest

from dfgx.frontier import k_front, k_max, k_max_wide

DATA = Path(__file__).parent / "data"
ROWS = list(csv.DictReader(open(DATA / "log_sizes.csv", newline="")))
LOGS = [r["dataset"] for r in ROWS]
FRONT_END = defaultdict(int)
for r in csv.DictReader(open(DATA / "exact_fronts.csv", newline="")):
    FRONT_END[r["dataset"]] = max(FRONT_END[r["dataset"]], int(r["k"]))


def ints(row):
    return {k: int(v) for k, v in row.items() if k != "dataset"}


@pytest.mark.parametrize("row", ROWS, ids=LOGS)
def test_windows_lie_on_the_certified_fronts(row):
    r = ints(row)
    V, E, km, h = r["V"], r["E"], r["k_min"], r["h_max"]
    main, wide = k_max(V, km, E), k_max_wide(V, km, E)
    assert km < main <= wide
    # the fronts of data/exact_fronts.csv (k_min .. min(2|V|, |E|)) cover both windows and the heuristics
    assert max(main, wide, min(h, E)) == k_front(V, km, E, h) <= FRONT_END[row["dataset"]]


def test_window_values():
    got = {r["dataset"]: k_max(*(int(r[c]) for c in ("V", "k_min", "E"))) for r in ROWS}
    assert got["BPIC-2015-municipality-1"] == 600          # 1.5 |V| = 600
    assert got["Logboek-3-casus-UWI"] == 21 and got["BPIC-2011"] == 939
    assert k_max_wide(400, 408, 4812) == 798               # 2(|V| - 1) = 798


def test_h_max_equals_the_largest_published_heuristic():
    sizes = defaultdict(list)
    for r in csv.DictReader(open(DATA / "ref1_heuristic_models.csv", newline="")):
        sizes[r["dataset"]].append(int(r["n_edges"]))
    assert {r["dataset"]: int(r["h_max"]) for r in ROWS} == {d: max(s) for d, s in sizes.items()}


def test_k_min_is_the_first_budget_of_the_fronts():
    first = {}
    for r in csv.DictReader(open(DATA / "exact_fronts.csv", newline="")):
        first[r["dataset"]] = min(first.get(r["dataset"], int(r["k"])), int(r["k"]))
    assert {r["dataset"]: int(r["k_min"]) for r in ROWS} == first
