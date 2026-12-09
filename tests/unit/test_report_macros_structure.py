"""The facts of the real-life logs for the text (dfgx.report.macros.structure)."""
from fractions import Fraction

from dfgx.frontier import FrontInfo
from dfgx.report import macros


def test_structure_macros():
    rows = [
        {"key": "A", "group": "real", "n_vertices": 12, "n_edges": 25, "k_min": 16, "k_max": 21, "k_star": 17,
         "cov_min": Fraction(1, 2)},
        {"key": "B", "group": "real", "n_vertices": 13, "n_edges": 77, "k_min": 12, "k_max": 19, "k_star": 14,
         "cov_min": Fraction(3, 4)},
        {"key": "X", "group": "synthetic", "n_vertices": 12, "n_edges": 22, "k_min": 13, "k_max": 18, "k_star": 15,
         "cov_min": Fraction(1, 3)},
    ]
    fronts = [FrontInfo("A", 12, 25, 100, tuple(range(16, 26)), (50, 90, 95, 97, 98, 99, 99.5, 99.7, 99.8, 99.9)),
              FrontInfo("B", 13, 77, 100, tuple(range(12, 25)), (40, 60, 80, 85, 88, 90, 91, 92, 92.5, 93, 99,
                                                                 99.5, 99.8))]
    fronts = [FrontInfo(f.name, f.V, f.E, 1000, f.ks, tuple(int(10 * w) for w in f.Ws)) for f in fronts]
    heur = {"A": {"G": 17, "TWE": 17, "TWE+G": 17, "SMf": 17, "SMf+G": 17},
            "B": {"G": 14, "TWE": 20, "TWE+G": 14, "SMf": 17, "SMf+G": 21}}
    kmin = {"A": {"n_optima": "1", "optima_complete": "True"}, "B": {"n_optima": "3", "optima_complete": "True"}}
    eqb = [{"dataset": "A", "rel_gap_w": Fraction(0)},
           {"dataset": "B", "rel_gap_w": Fraction(1, 10), "heuristic": {"p_ent": 0.75},      # P_ent = 0 of the
            "exact": {"p_ent": {"value": 0.0, "lo": 0.0, "hi": 0.70}}},                     # canonical optimum
           {"dataset": "X", "rel_gap_w": Fraction(0), "heuristic": {"p_ent": 0.5},
            "exact": {"p_ent": {"value": 0.0, "lo": 0.0, "hi": 0.0}}}]
    for r in rows:
        r["prominence"] = Fraction(1, 4) if r["key"] == "A" else Fraction(1, 2)
    m = macros.structure({"rows": rows}, fronts, heur, kmin, eqb).macros
    v = {k: x["value"] for k, x in m.items()}
    assert v["WindowGuardN"] == 1 and v["WindowCapN"] == 0          # A: 16 + 5 > 18
    assert v["KminPathN"] == 1 and v["KminPerVMax"] == Fraction(16, 12)
    assert v["KneePosMin"] == Fraction(1, 5) and v["KneeAtEndN"] == 0
    assert v["KneePromMin"] == Fraction(1, 4) and v["KneePromMedian"] == Fraction(3, 8)
    assert v["KneeMeanGainRule"] == 2 and v["FrontNonConcave"] == 0     # the windows end at 21 and 19
    assert v["OptKminUniqueN"] == 1 and v["OptKminMultiN"] == 1
    assert v["HeurAtKminN"] == 0 and v["DeltaEBestMin"] == 1 and v["DeltaEBestMax"] == 2
    assert v["DeltaERelBestMin"] == Fraction(1, 16) and v["DeltaERelBestMax"] == Fraction(1, 6)
    assert v["DeltaEMaxSMfG"] == 9 and v["GreedyWithinBound"] == 1     # B: SMf+G 21 > 19
    assert v["GreedyOverBoundMax"] == 21 and v["GreedyOverBoundLimit"] == 19
    assert v["TWEOverBound"] == 1 and v["SMfOverBound"] == 0
    assert v["EqbWPairs"] == 2 and v["EqbWZeroN"] == 1               # the synthetic example is left out
    assert v["EqbPentZeroN"] == 1 and m["EqbPentZeroLow"]["kind"] == "pp"
    assert abs(v["EqbPentZeroLow"] + 0.75) < 1e-12 and abs(v["EqbPentZeroHigh"] + 0.05) < 1e-12
    assert v["CovKminMin"] == Fraction(1, 2)
