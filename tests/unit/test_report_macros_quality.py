"""Macros of the pairs of the box-plot figure, the exact models, the smallest Holm p, the robustness
checks, dominance, the decomposition and the coverage at the knee."""
from fractions import Fraction

from dfgx.report import macros


def slot(kind, k, W, fit, prec=None, n_optima=1, fit_range=None, prec_range=None, status=None):
    flo, fhi = fit_range or (fit, fit)
    plo, phi = prec_range or (prec, prec)
    n = 2 if fit_range else 1
    return {"kind": kind, "k": k, "W": W, "n_optima": n_optima, "status": [status or {}],
            "fitness": {"value": fit, "lo": flo, "hi": fhi, "n": n},
            "p_ent": {"value": prec, "lo": plo, "hi": phi, "n": 0 if prec is None else (2 if prec_range else 1)}}


def log_values(shift=0):
    h = {fam: slot("heuristic", 20 + shift, 80, Fraction(1, 2)) for fam in macros.FAMILIES}
    h["TWE"] = slot("heuristic", 25, 90, Fraction(3, 4))
    return {**h,
            "OM": slot("reference", 15, 60, Fraction(1, 3), 0.0, status={"p_ent": "empty_intersection"}),
            "OKnee3": slot("reference", 18, 88, Fraction(1, 4), 0.6, n_optima=2,
                          fit_range=(Fraction(1, 4), Fraction(3, 10)), prec_range=(0.6, 0.9))}


def test_box_pairs_and_exact_models():
    values = {"A": log_values(), "B": log_values(shift=-3)}
    w_full = {"A": 100, "B": 200}
    v = {k: x["value"] for k, x in macros.box_pairs(values, w_full, ["A", "B", "X"]).macros.items()}
    assert v["BoxPairsN"] == 10
    assert v["BoxEdgesOKneeThreeFewer"] == 6                                  # B: 18 > 17 except TWE (25)
    assert v["BoxEdgesOKneeThreePlainMedian"] == (Fraction(-7, 25) + Fraction(-1, 10)) / 2
    assert v["BoxWeightOKneeThreeGreedyMedian"] == (Fraction(8, 100) + Fraction(8, 200)) / 2
    assert v["BoxEdgesOKneeThreeGreedyFewer"] == 3 and v["BoxEdgesOKneeThreeGreedyN"] == 6
    e = {k: x["value"] for k, x in macros.exact_models(values, ["A", "B"]).macros.items()}
    assert e["PrecOMEmptyN"] == 2
    assert e["FitNonMonotoneN"] == 2 and e["FitKneeBelowKminN"] == 2       # OKnee3 (18) below OM (15)
    assert e["OptMultiLogsN"] == 2
    assert e["OptSpreadFitMax"] == 5 and abs(float(e["OptSpreadPrecMax"]) - 30) < 1e-9
    assert e["KneeOptMultiN"] == 2 and e["KneeOptSpreadFitMax"] == 5
    assert abs(float(e["KneeOptSpreadPrecMax"]) - 30) < 1e-9


def test_smallest_holm_p():
    comp = {"model": "G", "n": 13, "wins": 9, "ties": 0, "losses": 4, "median_difference": Fraction(1, 10),
            "wilcoxon": {"p_exact": "1/8"}, "p_holm_exact": "3/8"}
    knee_comparisons = {"analyses": {"OKnee3": {"logs": ["a"], "comparisons": [comp, dict(comp, model="TWE", p_holm_exact="1/4")]}}}
    v = {k: x["value"] for k, x in macros.comparisons(knee_comparisons, "Fit").macros.items()}
    assert v["FitPHolmMin"] == Fraction(1, 4)
    fam = {"n": 13, "wins": 11, "ties": 1, "losses": 1, "depends_on_optimum": 0,
           "median_difference": Fraction(1, 4), "mean_difference": Fraction(1, 5)}
    stats = {"fitness": {"families": {"G": dict(fam, p_holm=Fraction(1, 100)), "TWE": dict(fam, p_holm=Fraction(3, 100))},
                         "all": {"n": 26, "wins": 22, "ties": 2, "losses": 2, "depends_on_optimum": 0}}}
    q = {k: x["value"] for k, x in macros.equal_budget(stats).macros.items()}
    assert q["EqbFitPHolmMin"] == Fraction(1, 100) and q["EqbFitPHolmMax"] == Fraction(3, 100)


def dom(n, dominated, cases=()):
    return {"n": n, "dominated": dominated, "logs": sorted({c["dataset"] for c in cases}) or ["a"],
            "cases": list(cases)}


def test_alternative_fitness_and_self_loops():
    comp = {"model": "G", "n": 13, "wins": 9, "ties": 0, "losses": 4, "median_difference": Fraction(1, 10),
            "wilcoxon": {"p_exact": "1/8"}, "p_holm_exact": "3/8"}
    fam = {"n": 13, "wins": 11, "ties": 1, "losses": 1, "depends_on_optimum": 0,
           "median_difference": Fraction(1, 4), "mean_difference": Fraction(1, 5)}
    d = {"either": dom(65, 30), "OM": dom(65, 10), "OKnee3": dom(65, 25)}
    alt = {"measure": "log",
           "knee_comparisons": {"fitness": {"analyses": {"OKnee3": {"logs": ["a"], "comparisons": [
               comp, dict(comp, model="TWE", wins=4, losses=9, p_holm_exact="1/4"), dict(comp, model="SMf", n=0)]}}}},
           "equal_budget_stats": {"fitness": {
               "families": {"G": dict(fam, p_holm=Fraction(1, 100)), "TWE": dict(fam, p_holm=Fraction(3, 100)),
                            "SMf": dict(fam, n=0)},
               "all": {"n": 26, "wins": 22, "ties": 2, "losses": 2, "depends_on_optimum": 0}}},
           "dominance": {"fitness": d, "precision": dict(d, either=dom(35, 19))}}
    v = {k: x["value"] for k, x in macros.alternative_fitness(alt).macros.items()}
    assert v == {"AltFitPHolmMin": Fraction(1, 4), "AltFitKneeWins": 13, "AltFitKneeTies": 0,
                 "AltFitKneeLosses": 13, "AltFitKneeN": 26, "AltEqbFitAllN": 26, "AltEqbFitAllWins": 22,
                 "AltEqbFitAllTies": 2, "AltEqbFitAllLosses": 2, "AltEqbFitPHolmMin": Fraction(1, 100),
                 "AltEqbFitPHolmMax": Fraction(3, 100), "AltDomFitCases": 65, "AltDomFitDominated": 30,
                 "AltDomPrecCases": 35, "AltDomPrecDominated": 19}
    loop = {k: x["value"] for k, x in macros.alternative_self_loops(alt).macros.items()}
    assert {k[4:] for k in loop} == {k[3:] for k in v} and loop["LoopDomPrecDominated"] == 19


def test_dominance_and_decomposition_macros():
    cases = [{"dataset": g, "family": f, "dominated": g == "A" or (g == "B" and f == "G"), "by": []}
             for g in ("A", "B", "C") for f in macros.FAMILIES]
    either = dom(15, 6, cases)
    d = {"fitness": {"either": either, "OM": dom(15, 1), "OKnee3": dom(15, 6)},
         "precision": {"either": dom(10, 5, cases[:10]), "OM": dom(10, 0), "OKnee3": dom(10, 5)}}
    v = {k: x["value"] for k, x in macros.dominance(d).macros.items()}
    assert v["DomFitEitherDominated"] == 6 and v["DomFitOMDominated"] == 1 and v["DomPrecOKneeThreeCases"] == 10
    assert v["DomFitAllFiveLogs"] == 1 and v["DomFitNoneLogs"] == 1 and v["DomFitEitherLogs"] == 3
    rows = [{"dataset": "A", "family": "G", "budget_shift": Fraction(-1, 10), "selection": Fraction(3, 10),
             "total": Fraction(1, 5)},
            {"dataset": "A", "family": "TWE", "budget_shift": Fraction(1, 10), "selection": Fraction(-1, 5),
             "total": Fraction(-1, 10)}]
    summ = {q: {"n": 1, "mean": Fraction(1, 10), "median": Fraction(1, 10)} for q in ("budget_shift", "selection",
                                                                                     "total")}
    dec = {"rows": rows, "groups": {"greedy": {"families": ["G", "TWE+G", "SMf+G"], **summ},
                                    "plain": {"families": ["TWE", "SMf"], **summ}}}
    gain = {"n": 13, "wins": 7, "ties": 0, "losses": 6, "median": Fraction(1, 50), "p": Fraction(1, 2),
            "rank_biserial": Fraction(1, 5)}
    v = {k: x["value"] for k, x in macros.decomposition(dec, gain).macros.items()}
    assert v["DecompGreedyBudgetShiftMean"] == Fraction(1, 10) and v["DecompGreedyBudgetShiftNegative"] == 1
    assert v["DecompPlainBudgetShiftNegative"] == 0 and v["DecompPlainTotalPositive"] == 0
    assert v["DecompKminToKneeWins"] == 7 and v["DecompKminToKneeLosses"] == 6


def test_fitness_measures():
    from dfgx.pipeline.stages.s11_analysis import FITNESS_MEASURES, fitness_value
    row = {"cost": "30000", "bwc": "100000", "trace_fitness_num": "3", "trace_fitness_den": "4"}
    assert FITNESS_MEASURES == ("trace", "log")
    assert fitness_value(row, "trace") == Fraction(3, 4) and fitness_value(row, "log") == Fraction(7, 10)
    try:
        fitness_value(row, "mean")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown measure accepted")


def test_front_coverage():
    rows = [{"group": "real", "cov_min": Fraction(1, 5), "cov_star": Fraction(3, 5)},
            {"group": "real", "cov_min": Fraction(1, 2), "cov_star": Fraction(4, 5)},
            {"group": "synthetic", "cov_min": Fraction(4, 5), "cov_star": Fraction(9, 10)}]
    v = {k: x["value"] for k, x in macros.fronts({"n_real": 2, "points_real": 10, "summary": None,
                                                  "rows": rows}).macros.items()}
    assert v["CovKneeMin"] == Fraction(3, 5) and v["CovKneeMax"] == Fraction(4, 5)
    assert v["CovKneeMedian"] == Fraction(7, 10) and v["CovGainMedian"] == 35
