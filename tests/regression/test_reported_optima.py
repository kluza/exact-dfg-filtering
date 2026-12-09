"""Reported models (canonical optima) and numbers of optima at k_min of the 13 logs.

Golden data: ``data/reported_optima.csv`` (see ``data/README.md``). ``reported_optimum``
runs with its default limits (10 optima, 600 s of enumeration). Where the enumeration
completes, the number of optima is exact and the model is picked from the list; elsewhere
the second MILP stage gives the model and the number of optima listed is a lower bound (10
when an eleventh optimum exists; fewer if the time limit is reached first, which depends on
the machine). The model itself never depends on the route. The default run covers the logs
where a budget takes at most a few seconds.
"""
import csv
from functools import cache
from pathlib import Path

import pytest

from dfgx.exact import ExactModel
from dfgx.io.tgf import model_hash, read_tgf

REPO = Path(__file__).resolve().parents[2]
DATA = Path(__file__).parent / "data"
with open(DATA / "reported_optima.csv", newline="") as fh:
    ROWS = list(csv.DictReader(fh))
FRONTS = {(r["dataset"], int(r["k"])): int(r["w_star"]) for r in csv.DictReader(open(DATA / "exact_fronts.csv"))}
SLOW = {"BPIC-2011", "BPIC-2014-Detail-Incident-Activity", "BPIC-2015-municipality-1", "BPIC-2018"}
BUDGETS = sorted({(r["dataset"], int(r["k"])) for r in ROWS})
EXPECTED = {(r["dataset"], int(r["k"])): r for r in ROWS}


@cache
def model(log: str) -> ExactModel:
    dfg, _ = read_tgf(REPO / f"data/dfgs/real-life/{log}-full.tgf")
    return ExactModel(dfg)


def test_golden_rows_are_consistent():
    assert len(ROWS) == 13 == len(BUDGETS) and len({r["dataset"] for r in ROWS}) == 13
    for r in ROWS:
        assert int(r["w_star"]) == FRONTS[(r["dataset"], int(r["k"]))]
        complete = r["optima_complete"] == "True"
        assert r["route"] == ("enumeration" if complete else "second_stage")
        if complete:
            assert 1 <= int(r["n_optima"]) <= 10 and r["n_optima_lower_bound"] == ""
        else:
            assert int(r["n_optima"]) == 10 and int(r["n_optima_lower_bound"]) > 10


@pytest.mark.parametrize("log, k", [pytest.param(*b, marks=pytest.mark.slow) if b[0] in SLOW else b for b in BUDGETS])
def test_reported_optimum(log, k):
    exp = EXPECTED[(log, k)]
    r = model(log).reported_optimum(k)
    assert r.W == int(exp["w_star"]) and r.unique is True
    assert model_hash(r.as_dfg()) == exp["model_hash"]          # the same model on either route
    if exp["optima_complete"] == "True":
        assert (r.n_optima, r.optima_complete, r.route) == (int(exp["n_optima"]), True, "enumeration")
    else:
        assert (r.optima_complete, r.route) == (False, "second_stage") and 1 <= r.n_optima <= 10
