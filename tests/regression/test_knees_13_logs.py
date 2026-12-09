"""Knees of the 13 certified fronts against knees computed independently of dfgx.

Fronts: ``data/exact_fronts.csv``. Windows: :mod:`dfgx.frontier.windows` with the logs' |V|, |E| and
k_min from ``data/log_sizes.csv``. Expected knees (simplified Kneedle):

* main window: computed with the legacy scripts, independently of dfgx; medians k*/|V| = 1.170
  and k*/k_min = 1.167, pooled median of the 26 ratios 1.167;
* wide window 2(|V| - 1): BPIC 2015 (508) and the pooled median 1.287 from the legacy scripts; the
  other knees from the fronts of the golden data with a separate implementation of Kneedle.
"""
import csv
import statistics
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import pytest

from dfgx.exact import ExactModel
from dfgx.frontier import (compute_front, concavity_violations, knee_bisection, kneedle, kneedle_s, l_method, max_curvature,
                           mean_gain_rule)
from dfgx.io.tgf import read_tgf
from dfgx.frontier import k_max, k_max_wide

REPO = Path(__file__).resolve().parents[2]
DATA = Path(__file__).parent / "data"
FRONTS = defaultdict(dict)
for r in csv.DictReader(open(DATA / "exact_fronts.csv", newline="")):
    FRONTS[r["dataset"]][int(r["k"])] = int(r["w_star"])
LOGS = {r["dataset"]: {k: int(v) for k, v in r.items() if k != "dataset"}
        for r in csv.DictReader(open(DATA / "log_sizes.csv", newline=""))}

MAIN = {"Logboek-3-casus-UWI": 17, "Road-Traffic-Fine-Management-Process": 14, "Sepsis-Cases-Event-Log": 21,
        "Hospital-Billing-Event-Log": 22, "BPIC-2012": 31, "BPIC-2017-Application-log": 35,
        "Conformance-Checking-Challenge-2019": 35, "BPIC-2014-Detail-Incident-Activity": 49, "BPIC-2018": 48,
        "BPIC-2019": 52, "BPIC-2020-Permit-Log": 62, "BPIC-2015-municipality-1": 461, "BPIC-2011": 852}
WIDE = {"Logboek-3-casus-UWI": 17, "Road-Traffic-Fine-Management-Process": 16, "Sepsis-Cases-Event-Log": 23,
        "Hospital-Billing-Event-Log": 23, "BPIC-2012": 36, "BPIC-2017-Application-log": 37,
        "Conformance-Checking-Challenge-2019": 40, "BPIC-2014-Detail-Incident-Activity": 55, "BPIC-2018": 56,
        "BPIC-2019": 54, "BPIC-2020-Permit-Log": 68, "BPIC-2015-municipality-1": 508, "BPIC-2011": 916}


def window_points(log, name):
    r = LOGS[log]
    end = {"main": k_max, "wide": k_max_wide}[name](r["V"], r["k_min"], r["E"])
    ks = [k for k in sorted(FRONTS[log]) if k <= end]
    return ks, [FRONTS[log][k] for k in ks]


def knee_table(name, detector=kneedle):
    return {log: detector(*window_points(log, name)) for log in LOGS}


def pooled(table):
    return statistics.median([Fraction(k, LOGS[log][c]) for log, k in table.items() for c in ("V", "k_min")])


def test_main_window_knees_and_medians():
    t = knee_table("main")
    assert t == MAIN
    assert round(statistics.median(Fraction(k, LOGS[n]["V"]) for n, k in t.items()), 3) == pytest.approx(1.170)
    assert round(statistics.median(Fraction(k, LOGS[n]["k_min"]) for n, k in t.items()), 3) == pytest.approx(1.167)
    assert round(float(pooled(t)), 3) == 1.167 and round(float(pooled(t)), 2) == 1.17


def test_wide_window():
    t = knee_table("wide")
    assert t == WIDE
    assert round(float(pooled(t)), 3) == 1.287


@pytest.mark.parametrize("name", ["main", "wide"])
def test_bisection_finds_the_knee(name):
    # a few values of W* instead of the whole window; holds on all 13 fronts in both windows
    for log, expected in {"main": MAIN, "wide": WIDE}[name].items():
        ks, _ = window_points(log, name)
        knee, used = knee_bisection(FRONTS[log].__getitem__, ks[0], ks[-1])
        assert knee == expected and len(used) < len(ks), log


@pytest.mark.parametrize("name", ["main", "wide"])
def test_kneedle_is_the_last_budget_whose_gain_exceeds_the_mean(name):
    # the reading of the knee in the article; holds on all 13 fronts in both windows
    assert knee_table(name) == knee_table(name, mean_gain_rule)


def test_other_detectors_on_the_main_window():
    # sensitivity S of Kneedle does not move the knee (S = 2 finds none on BPIC 2012)
    assert knee_table("main", kneedle_s) == MAIN
    s2 = knee_table("main", lambda ks, Ws: kneedle_s(ks, Ws, S=2))
    assert {n for n, k in s2.items() if k != MAIN[n]} == {"BPIC-2012"} and s2["BPIC-2012"] is None
    # L-method (disjoint lines, Salvador and Chan 2004) and maximum curvature: pooled ratios
    assert round(float(pooled(knee_table("main", l_method))), 3) == 1.142
    assert round(float(pooled(knee_table("main", max_curvature))), 3) == 1.167


def test_non_concave_fronts():
    # found before dfgx: BPIC 2017 at k = 32, BPIC 2015 at k = 415, 457 and 500; all others concave
    found = {log: concavity_violations(sorted(f), [f[k] for k in sorted(f)]) for log, f in FRONTS.items()}
    assert {log: v for log, v in found.items() if v} == {"BPIC-2017-Application-log": [32],
                                                          "BPIC-2015-municipality-1": [415, 457, 500]}


@pytest.mark.parametrize("log", ["Logboek-3-casus-UWI", "Road-Traffic-Fine-Management-Process",
                                 "Sepsis-Cases-Event-Log", "Conformance-Checking-Challenge-2019"])
def test_compute_front_reproduces_the_certified_front(log, tmp_path):
    dfg, _ = read_tgf(REPO / f"data/dfgs/real-life/{log}-full.tgf")
    f = compute_front(ExactModel(dfg), max(FRONTS[log]), cache=tmp_path / f"{log}.jsonl")
    assert dict(zip(f.ks, f.Ws)) == FRONTS[log]
