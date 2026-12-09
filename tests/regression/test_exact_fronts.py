"""The HiGHS model reproduces the certified fronts W*(k) computed with the legacy code, before dfgx.

Golden data: ``data/exact_fronts.csv`` (see ``data/README.md``). The default run checks
the whole front of the seven small logs and a few budgets of the others; ``-m slow`` adds
the whole fronts of the larger logs and BPIC 2015.
"""
import csv
from collections import defaultdict
from functools import cache
from pathlib import Path

import pytest

from dfgx.exact import ExactModel, canonical_among
from dfgx.io.tgf import model_hash, read_tgf

REPO = Path(__file__).resolve().parents[2]
REAL = REPO / "data/dfgs/real-life"
FRONTS: dict[str, dict[int, int]] = defaultdict(dict)
with open(Path(__file__).parent / "data/exact_fronts.csv", newline="") as fh:
    for row in csv.DictReader(fh):
        FRONTS[row["dataset"]][int(row["k"])] = int(row["w_star"])

SMALL = ["BPIC-2012", "BPIC-2017-Application-log", "Conformance-Checking-Challenge-2019",
         "Hospital-Billing-Event-Log", "Logboek-3-casus-UWI", "Road-Traffic-Fine-Management-Process",
         "Sepsis-Cases-Event-Log"]
LARGE = ["BPIC-2011", "BPIC-2014-Detail-Incident-Activity", "BPIC-2018", "BPIC-2019", "BPIC-2020-Permit-Log"]
HUGE = ["BPIC-2015-municipality-1"]
assert sorted(SMALL + LARGE + HUGE) == sorted(FRONTS) == sorted(p.name.removesuffix("-full.tgf")
                                                                  for p in REAL.glob("*-full.tgf"))


@cache
def model(log: str) -> ExactModel:
    dfg, _ = read_tgf(REAL / f"{log}-full.tgf")
    return ExactModel(dfg)


def sample(log: str) -> list[int]:
    ks = sorted(FRONTS[log])
    return sorted({ks[1], ks[len(ks) // 2], ks[-1]})


@pytest.mark.parametrize("log", SMALL + LARGE)
def test_kmin_lexico(log):
    r = model(log).kmin_lexico()
    k_min = min(FRONTS[log])
    assert (r.k, r.W, r.certified) == (k_min, FRONTS[log][k_min], True)


@pytest.mark.slow
@pytest.mark.parametrize("log", HUGE)
def test_kmin_lexico_huge(log):
    test_kmin_lexico(log)


@pytest.mark.parametrize("log", SMALL)
def test_front_small(log):
    m = model(log)
    assert {k: m.fixed_k(k).W for k in FRONTS[log]} == FRONTS[log]


@pytest.mark.parametrize("log, k", [(log, k) for log in LARGE for k in sample(log)])
def test_front_sample(log, k):
    r = model(log).fixed_k(k)
    assert (r.W, r.certified) == (FRONTS[log][k], True)


@pytest.mark.slow
@pytest.mark.parametrize("log", LARGE)
def test_front_large(log):
    m = model(log)
    assert {k: m.fixed_k(k).W for k in FRONTS[log]} == FRONTS[log]


@pytest.mark.slow
@pytest.mark.parametrize("k", [472, 481, 489, 495, 496, 633, 675])
def test_front_bpic2015_budgets(k):
    log = HUGE[0]
    assert model(log).fixed_k(k).W == FRONTS[log][k]


# Budgets with several optima (found with the legacy code): the number of optima, and the canonical one
SEVERAL_OPTIMA = [("Sepsis-Cases-Event-Log", 21, 2), ("Conformance-Checking-Challenge-2019", 37, 10),
                  ("Conformance-Checking-Challenge-2019", 39, 5), ("BPIC-2020-Permit-Log", 65, 2)]
# model_hash (canonical TGF, dfgx.io.tgf) of the canonical optimum, pinned
CANONICAL_HASH = {
    ("Sepsis-Cases-Event-Log", 21): "d275d9748d9d47e3f5d14febda2cee835a787fce7aa01422bd5252b1405332da",
    ("Conformance-Checking-Challenge-2019", 37): "84aa8fd02c8932826fc26f6750d87be2783d60919226c8e62cff6500b708e1c5",
    ("Conformance-Checking-Challenge-2019", 39): "a68ad1dcaa87b5b8d60fd753273ad52f780bd47e9183920ca095e2ea8d3e6040",
    ("BPIC-2020-Permit-Log", 65): "ff7438d25d04a7d0aaf9e8bc1e7f3616bc7999af75d5f8c07c8024824de115f2",
}


@pytest.mark.parametrize("log, k, n_optima", SEVERAL_OPTIMA)
def test_several_optima_and_canonical_choice(log, k, n_optima):
    m = model(log)
    enum = m.enumerate_optima(k)
    assert (enum.W, enum.n_optima, enum.complete) == (FRONTS[log][k], n_optima, True)
    canon = m.canonical_optimum(k, enum.W, check_unique=True)
    best, unique = canonical_among(enum.optima)
    assert unique and canon.unique
    assert set(canon.edges) == set(enum.optima[best])
    assert model_hash(canon.as_dfg()) == CANONICAL_HASH[(log, k)]


def test_unique_optimum_is_its_own_canonical_choice():
    m = model("Sepsis-Cases-Event-Log")
    enum = m.enumerate_optima(20)
    assert enum.complete and enum.n_optima == 1
    assert set(m.canonical_optimum(20, enum.W).edges) == set(enum.optima[0]) == set(m.fixed_k(20).edges)
