"""Generators of the runtime, equal-size and knee tables and of the quality and runtime macros on
small data (round trip, layout)."""
from fractions import Fraction as F

import pytest

from dfgx.report import macros, problems
from dfgx.report.cells import Cells
from dfgx.report.tables import comparison, equal_size, runtime
from dfgx.report.tables.common import describe
from dfgx.stats import knee_comparisons, decomposition, dominance, equal_budget_stats, paired_gain

UTI, ROAD, SEP = "Logboek-3-casus-UWI", "Road-Traffic-Fine-Management-Process", "Sepsis-Cases-Event-Log"


def metric(v, lo=None, hi=None):
    return {"value": v, "lo": v if lo is None else lo, "hi": v if hi is None else hi}


def test_knee_table():
    logs = [UTI, ROAD, SEP]
    fit = {g: {"OKnee3": F(70 + i, 100), "G": F(50 + i, 100), "TWE": F(75, 100),
               "TWE+G": F(50 + i, 100), "SMf": F(60, 100), "SMf+G": F(55, 100), "OM": F(40, 100)}
           for i, g in enumerate(logs)}
    prec = {g: {m: (0.9 if m != "G" else 0.95) for m in fit[g]} for g in logs[:2]}
    r_fit, r_prec = knee_comparisons(fit, "fitness", n_boot=200), knee_comparisons(prec, "p_ent", tests="none", n_boot=200)
    values = {g: {m: {"k": (20 if m == "OKnee3" else 10 if m == "OM" else 25 if m in ("TWE", "SMf") else 22)}
                  for m in fit[g]} for g in logs}
    data = comparison.data(r_fit, r_prec, values)
    assert data["n_logs"] == 3 and data["n_prec"] == 2 and data["holm_over"] == 5
    assert [b["control"] for b in data["blocks"]] == ["OKnee3"]
    rows = data["blocks"][0]["rows"]
    g = next(r for r in rows if r["model"] == "G")
    assert (g["fitness"]["wins"], g["fitness"]["losses"], g["fitness"]["median_difference"]) == (3, 0, F(20, 100))
    assert g["fitness"]["p_holm"] is not None and g["p_ent"]["losses"] == 2 and g["size"] == F(-2, 22)
    t = next(r for r in rows if r["model"] == "TWE")
    assert t["fitness"]["losses"] == 3 and t["size"] == F(-5, 25) and t["smaller"] == 3
    assert problems(comparison, data) == []
    tex = comparison.render(Cells(data))
    assert r"G & $-9$\% & 3/0/0 & $+20$" in tex and "Dom." not in tex


def test_knee_table_with_two_knee_models():
    logs = [UTI, ROAD, SEP]
    fit = {g: {"OKnee3": F(70 + i, 100), "OKnee4": F(72 + i, 100), "G": F(50 + i, 100), "TWE": F(75, 100),
               "TWE+G": F(50 + i, 100), "SMf": F(60, 100), "SMf+G": F(55, 100), "OM": F(40, 100)}
           for i, g in enumerate(logs)}
    prec = {g: {m: 0.9 for m in fit[g]} for g in logs[:2]}
    controls = ("OKnee3", "OKnee4")
    r_fit = knee_comparisons(fit, "fitness", controls=controls, n_boot=200)
    r_prec = knee_comparisons(prec, "p_ent", controls=controls, tests="none", n_boot=200)
    sizes = {"OKnee3": 20, "OKnee4": 23, "OM": 10, "TWE": 25, "SMf": 25}
    values = {g: {m: {"k": sizes.get(m, 22)} for m in fit[g]} for g in logs}
    data = comparison.data(r_fit, r_prec, values)
    assert [b["control"] for b in data["blocks"]] == ["OKnee3", "OKnee4"] and data["holm_over"] == 10
    holm_all = {(r["control"], r["model"]): F(r["p_holm_all_exact"]) for r in r_fit["holm_all"]["comparisons"]}
    four = data["blocks"][1]["rows"]
    assert all(r["fitness"]["p_holm"] == holm_all["OKnee4", r["model"]] for r in four)
    assert next(r for r in four if r["model"] == "TWE")["size"] == F(-2, 25)
    assert problems(comparison, data) == []
    tex = comparison.render(Cells(data))
    assert r"\textit{$\mathrm{OPT}(k^*_4)$, wide knee}" in tex and r"(Section~\ref{sec:setup_stats})" in tex
    assert r"Heuristic $H$ & $\tilde\Delta k$ & $+/=/-$" in tex and r"\textbf" not in tex and "\\footnotesize" in tex


def test_equal_size_table():
    rows = [dict(r, exact={"fitness": r["exact"]["fitness"]["value"], "p_ent": r["exact"]["p_ent"]["value"]},
                 exact_lo={}, exact_hi={}) for r in eqb_rows()]
    stats = equal_budget_stats(rows)
    data = equal_size.data(stats, {"G": F(1, 4), "TWE": F(1, 10)})
    g = data["rows"][0]
    assert g["model"] == "G" and g["fitness"]["wins"] == 1 and g["fitness"]["rank_biserial"] == 1
    assert g["p_ent"]["wins"] == 1 and data["rows"][1]["fitness"] is not None   # TWE on Road
    assert data["n_logs"] == 1 and data["n_prec"] == 1
    assert problems(equal_size, data) == []
    tex = equal_size.render(Cells(data))
    assert r"G & 25\% & 1/0/0 & $+23$ & $+1.00$ & --- & 1/0/0 & $+3$" in tex


def eqb_rows():
    def row(ds, fam, k, hh, wh, fh, ph, we, fe, pe, lo=None, hi=None, n=1):
        return {"dataset": ds, "family": fam, "k": k,
                "heuristic": {"model_hash": hh, "W": wh, "fitness": fh, "p_ent": ph},
                "exact": {"W": we, "n_optima": n, "optima_complete": True, "fitness": metric(fe, lo, hi),
                          "p_ent": metric(pe)}}
    return [row(ROAD, "G", 14, "g", 528471, F(6532, 10000), 0.9612, 643674, F(8805, 10000), 0.9926),
            row(ROAD, "TWE+G", 14, "g", 528471, F(6532, 10000), 0.9612, 643674, F(8805, 10000), 0.9926),
            row(ROAD, "TWE", 17, "t", 650901, F(8938, 10000), 0.9688, 686952, F(9684, 10000), 0.9048),
            row(SEP, "SMf", 39, "s", 490, F(7513, 10000), None, 498, F(7600, 10000), None,
                F(7419, 10000), F(7758, 10000), 5)]


def runtime_input():
    summary = []
    for ds, base in ((UTI, 0.001), (ROAD, 0.01)):
        for p in runtime.PROBLEMS:
            for cuts, f in (("True", 1), ("False", 3)):
                mult = 4 if p == "minsize" else 1
                summary.append({"dataset": ds, "problem": p, "k": "16", "cuts": cuts, "gap": "0.0", "n": "10",
                                "censored": "True" if (ds == ROAD and cuts == "False" and p == "lex") else "False",
                                "mean": str(base * f * mult), "sd": "0.0001", "median": str(base * f * mult),
                                "min": "", "max": "", "w_star": "" if p == "minsize" else "100", "w_loss_max": "",
                                "w_loss_rel_max": ""})
    summary.append(dict(summary[0], dataset="example-01"))
    speed = {"per_dataset": {UTI: {"speedup": 3.0, "censored": False}, ROAD: {"speedup": 3.0, "censored": True}},
             "n": 2, "median_speedup": 3.0, "faster": 2, "p_two_sided": "1/2", "p_greater": "1/4", "censored": 1}
    settings = {"reps": 10, "warmup": 1, "solver": {"threads": 1, "random_seed": 0}, "highs": "1.15.1"}
    kmin = {UTI: {"k_min": "16", "lp_bound_cuts": "16.0", "lp_bound_nocuts": "3.2"},
            ROAD: {"k_min": "12", "lp_bound_cuts": "11.5", "lp_bound_nocuts": "3.0"}}
    return summary, speed, settings, kmin


def test_runtime_table():
    summary, speed, settings, kmin = runtime_input()
    data = runtime.data(summary, speed, settings, kmin)
    assert [r["key"] for r in data["rows"]] == [UTI, ROAD]
    u, r = data["rows"]
    assert u["two_stage"]["median"] == 5.0 and u["lp_gap_cuts"] == 0 and u["lp_gap_nocuts"] == F("12.8")
    assert r["lp_gap_cuts"] == F(1, 2) and r["lp_gap_nocuts"] == 9          # LP gaps in edges, k_min - z_LP
    assert problems(runtime, data) == []
    tex = runtime.render(Cells(data))
    assert r"UTI Cases & 1 & 4 & 1 & 5 & 1 & 3.0$\times$ & 12.80 & 0 \\" in tex and "time (ms)" in tex
    assert r"Road Traffic Fines & 10 & 40 & 10 & 50 & 10" in tex and "largest standard deviation is 10.0\\% of its mean" in tex
    assert r"$\geq$\,3.0$\times$" in tex and r"Road Traffic Fines & 10 & 40 & 10 & 50 & 10 & $\geq$\,3.0$\times$ & 9.00 & 0.50 \\" in tex
    assert "number of runs, if fewer than" not in tex         # no cell with n < reps
    assert data["censored_without_cuts"] == [{"key": ROAD, "label": "Road Traffic Fines", "problem": "lex"}]
    assert r"($\geq$: a run without the cuts reached the time limit)" in tex
    two = [dict(s, censored="True") if (s["dataset"], s["problem"], s["cuts"]) == (UTI, "kmin", "False") else s
           for s in summary]
    tex = runtime.render(Cells(runtime.data(two, speed, settings, kmin)))
    assert tex.count("reached the time limit") == 1                 # one generic note for any number of cases
    plain = [dict(s, censored="False") for s in summary]
    assert "reached the time limit" not in runtime.render(Cells(runtime.data(plain, speed, settings, kmin)))
    summary[0]["n"] = "4"                                     # UTI, lex with cuts
    data = runtime.data(summary, speed, settings, kmin)
    assert data["short"] and problems(runtime, data) == []
    tex = runtime.render(Cells(data))
    assert r"UTI Cases & 1 {\scriptsize($n$ = 4)} & 4" in tex and r"($n$ = \dots): number of runs, if fewer than" in tex
    empty = runtime.data([], {}, {}, kmin)                     # runtime disabled: the LP gaps only
    assert [r["lex"] for r in empty["rows"]] == [None, None] and problems(runtime, empty) == []
    m = macros.runtime(summary, speed, settings, [UTI, ROAD]).macros
    assert m["TimeLexMax"]["value"] == 0.01 and m["TimeLexUnderOne"]["value"] == 2
    assert m["TimeCutsP"]["value"] == F(1, 2) and m["TimeTwoStageMax"]["value"] == 0.05
    assert m["TimeTwoStageSlowerN"]["value"] == 2 and float(m["TimeTwoStageRatioMax"]["value"]) == pytest.approx(5)
    lp = macros.lp_bounds({k: dict(v, k_min=int(v["k_min"])) for k, v in kmin.items()}, [UTI, ROAD]).macros
    assert lp["LpCutsTightN"]["value"] == 2 and lp["LpGapNoCutsMax"]["value"] == F(16 - F("3.2"), 16)


def test_quality_macros():
    rows = [dict(r, exact={"fitness": r["exact"]["fitness"]["value"], "p_ent": r["exact"]["p_ent"]["value"]},
                 exact_lo={}, exact_hi={}) for r in eqb_rows()]
    stats = equal_budget_stats(rows)
    m = macros.equal_budget(stats, {"G": F(1, 4)}).macros
    assert m["EqbFitGWins"]["value"] == 1 and m["EqbFitAllN"]["value"] == 4 and m["EqbWGapGMedian"]["value"] == F(1, 4)
    assert "EqbFitGPHolm" not in m                       # one log: descriptive
    dec = decomposition([{"dataset": ROAD, "family": "G", "f_ref": F(9, 10), "f_opt": F(8, 10), "f_heur": F(5, 10)}])
    m = macros.decomposition(dec, paired_gain({UTI: F(1), ROAD: F(1, 2)}, {UTI: F(1, 2), ROAD: F(1, 4)})).macros
    assert m["DecompGreedySelectionMean"]["value"] == F(3, 10) and m["DecompKminToKneeWins"]["value"] == 2
    assert m["DecompGreedyBudgetShiftMean"]["value"] == F(1, 10)
    assert "DecompPlainSelectionMean" not in m and m["DecompPlainN"]["value"] == 0
    models = {ROAD: {f: {"k": 14, "fitness": F(1, 2), "p_ent": 0.9} for f in ("G", "TWE", "TWE+G", "SMf", "SMf+G")}
              | {"OKnee3": {"k": 14, "fitness": F(6, 10), "p_ent": 0.95}, "OM": {"k": 12, "fitness": F(1, 4),
                                                                               "p_ent": 0.5}}}
    dom = {what: {by: dominance(models, exact_models=ms, precision=what == "precision")
                  for by, ms in (("either", ("OM", "OKnee3")), ("OM", ("OM",)), ("OKnee3", ("OKnee3",)))}
           for what in ("fitness", "precision")}
    m = macros.dominance(dom).macros
    assert (m["DomPrecEitherCases"]["value"], m["DomPrecEitherDominated"]["value"]) == (5, 5)
    assert m["DomFitOMDominated"]["value"] == 0 and m["DomFitAllFiveLogs"]["value"] == 1
    m = macros.descriptive("fitness", {"OKnee3": describe([F(1, 2), F(3, 4)]), "G": None},
                           {"OM": (F(1, 10), F(3, 10))})
    assert set(m.macros) == {"FitOKneeThreeMean", "FitOKneeThreeMedian", "FitOMMin", "FitOMMax"}
    assert all(x["options"] == {"places": 2} for x in m.macros.values())         # as in the comparison table
    data = macros.data(m)
    assert problems(macros, data) == []
