"""The structural tables and the macros from the golden data of the 13 logs.

Inputs: ``data/ref1_dfg_facts.csv`` (facts of the DFGs), ``ref1_heuristic_models.csv`` and
``reported_optima.csv`` (minimum table), ``exact_fronts.csv`` with ``log_sizes.csv`` (front
table), the synthetic examples of [1] (fronts solved here, up to the end of both knee windows),
and the legacy fitness table for the macros of the comparisons (its second exact model stands in
for the knee model). Checks: the round trip of every file,
the values against their sources, and that a LaTeX document with the tables and macros compiles
(when pdflatex is installed).
"""
import csv
from collections import defaultdict
from fractions import Fraction
from functools import cache
from pathlib import Path

import pytest

from dfgx.exact import ExactModel
from dfgx.frontier import FrontInfo, compute_front
from dfgx.io.tgf import read_tgf
from dfgx.frontier import k_max, k_max_wide
from dfgx.report import check, macros, write
from dfgx.report.tables import optima, pareto
from dfgx.stats import knee_comparisons

REPO = Path(__file__).resolve().parents[2]
DATA = Path(__file__).parent / "data"


def rows(name):
    return list(csv.DictReader(open(DATA / name, newline="")))


FIELDS = ("n_activities", "n_vertices", "n_edges_with_loops", "n_self_loops", "n_edges", "w_full")
FACTS = {r["dataset"]: {k: int(r[k]) for k in FIELDS} for r in rows("ref1_dfg_facts.csv")}
W_FULL = {r["dataset"]: int(r["w_full"]) for r in rows("ref1_dfg_facts.csv")}
POL = {r["dataset"]: r for r in rows("log_sizes.csv")}
ALG = {"greedy": "G", "two-ways-edmonds": "TWE", "two-ways-edmonds-greedy": "TWE+G", "splitminer-filtering": "SMf",
       "splitminer-filtering-greedy": "SMf+G"}
HEUR = defaultdict(dict)
for r in rows("ref1_heuristic_models.csv"):
    HEUR[r["dataset"]][ALG[r["algorithm"]]] = int(r["n_edges"])
KMIN = {r["dataset"]: dict(r, k_min=r["k"]) for r in rows("reported_optima.csv") if r["k"] == POL[r["dataset"]]["k_min"]}
FR = defaultdict(dict)
for r in rows("exact_fronts.csv"):
    FR[r["dataset"]][int(r["k"])] = int(r["w_star"])
FRONTS = [FrontInfo(n, int(p["V"]), int(p["E"]), W_FULL[n], tuple(sorted(FR[n])), tuple(FR[n][k] for k in sorted(FR[n])))
          for n, p in POL.items()]
MAIN = {"Logboek-3-casus-UWI": 17, "Road-Traffic-Fine-Management-Process": 14, "Sepsis-Cases-Event-Log": 21,
        "Hospital-Billing-Event-Log": 22, "BPIC-2012": 31, "BPIC-2017-Application-log": 35,
        "Conformance-Checking-Challenge-2019": 35, "BPIC-2014-Detail-Incident-Activity": 49, "BPIC-2018": 48,
        "BPIC-2019": 52, "BPIC-2020-Permit-Log": 62, "BPIC-2015-municipality-1": 461, "BPIC-2011": 852}


@cache
def examples():
    out = []
    for n in ("example-01", "example-02"):
        dfg, _ = read_tgf(REPO / f"data/dfgs/synthetic/{n}.dgf")
        model = ExactModel(dfg.without_self_loops())
        V, E = FACTS[n]["n_vertices"], FACTS[n]["n_edges"]
        k_min = model.kmin_lexico().k
        f = compute_front(model, max(k_max(V, k_min, E), k_max_wide(V, k_min, E)))
        out.append(FrontInfo(n, V, E, W_FULL[n], f.ks, f.Ws))
    return out


@cache
def outputs(tmp):
    tables = {optima: optima.data(FACTS, HEUR, KMIN), pareto: pareto.data(FRONTS + examples())}
    names = {"Optimal Minimal": "OM", "Optimal Rho": "OKnee3", "Heuristic Greedy": "G",
             "Heuristic TWE": "TWE", "Heuristic TWE+G": "TWE+G", "Heuristic SMf": "SMf", "Heuristic SMf+G": "SMf+G"}
    fit = defaultdict(dict)
    for r in rows("stats_legacy_fitness.csv"):
        if r["algorithm"] in names:
            fit[r["dataset"]][names[r["algorithm"]]] = float(r["fitness_legacy"])
    numbers = macros.data(macros.fronts(tables[pareto]), macros.comparisons(knee_comparisons(fit, "fitness", n_boot=1000), "Fit"),
                          macros.structure(tables[pareto], FRONTS, HEUR, KMIN))
    out = Path(tmp)
    for gen, data in [*tables.items(), (macros, numbers)]:
        write(gen, data, out)
    return out, tables, numbers


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return outputs(str(tmp_path_factory.mktemp("paper")))


@pytest.mark.parametrize("gen", [optima, pareto, macros],
                         ids=lambda g: g.FILE)
def test_round_trip(built, gen):
    assert check(gen, built[0]) == []


def test_values_against_their_sources(built):
    _, tables, numbers = built
    assert all(FACTS[k]["n_edges"] == FACTS[k]["n_edges_with_loops"] - FACTS[k]["n_self_loops"] for k in FACTS)
    minimum = {r["key"]: r for r in tables[optima]["rows"]}
    assert len(minimum) == 13 and all((r["n_vertices"], r["n_edges"]) == (FACTS[k]["n_vertices"], FACTS[k]["n_edges"])
                                 for k, r in minimum.items())
    assert all((r["k_min"], r["w_star"]) == (int(KMIN[k]["k"]), int(KMIN[k]["w_star"])) for k, r in minimum.items())
    assert minimum["BPIC-2011"]["optima"] == {"value": 10, "complete": False}
    assert minimum["BPIC-2015-municipality-1"]["optima"] == {"value": 8, "complete": True}
    assert all(r["gap"] == min(HEUR[k].values()) - r["k_min"] for k, r in minimum.items())
    front = {r["key"]: r for r in tables[pareto]["rows"]}
    assert {k: front[k]["k_star"] for k in MAIN} == MAIN
    assert all(front[k]["points"] == k_max(int(POL[k]["V"]), int(POL[k]["k_min"]), int(POL[k]["E"]))
               - int(POL[k]["k_min"]) + 1 for k in MAIN)
    assert tables[pareto]["points_real"] == sum(front[k]["points"] for k in MAIN)
    assert (front["example-01"]["k_star"], front["example-02"]["k_star"]) == (15, 14)     # the knees of the two examples
    assert float(numbers["macros"]["FitOKneeThreevsGP"]["value"]) == 0.01708984375             # legacy statistics, exact
    assert numbers["macros"]["FitOKneeThreevsGWins"]["value"] == 11
    v = {k: x["value"] for k, x in numbers["macros"].items()}
    assert (v["DeltaERelBestMin"], v["DeltaERelBestMax"]) == (Fraction(1, 16), Fraction(22, 41))     # 6% and 54%


def test_rendered_lines(built):
    out = built[0]
    minimum = (out / "table_optima_comparison.tex").read_text()
    assert r"BPIC 2011 (Hospital Log) & 626 & 4\,124 & 918 & 1\,121 & 924 & 1\,155 & 928 & \textbf{824} & 27\,334 & " \
           r"$\geq$\,10 & $+94$ & 11\% \\" in minimum
    front = (out / "table_pareto_summary.tex").read_text()
    assert r"UTI Cases & 12 & 25 & 16 (52\%) & \textbf{17} (90\%) & \textbf{17} (90\%) & 6 / 7 & 4 / 5 & " \
           r"--- / --- & --- / --- \\" in front            # no solve times in the golden data
    nums = (out / "numbers.tex").read_text()
    assert r"\newcommand{\FitOKneeThreevsGPHolm}{0.085}" in nums


def test_latex_compiles(built, tmp_path, compile_tables):
    out, _, numbers = built
    compile_tables(out, [g.FILE for g in (optima, pareto)], tmp_path,
                   numbers["macros"])
