"""Equal-budget statistics, decomposition, gain and dominance (dfgx.stats.quality)."""
from fractions import Fraction as F

import pytest

from dfgx.stats import decomposition, dominance, equal_budget_stats, paired_gain, signed_rank
from dfgx.stats.quality import holm_testable, outcome


def test_outcome():
    assert outcome(F(1, 2), None, None, F(1, 4)) == "win"
    assert outcome(F(1, 4), None, None, F(1, 2)) == "loss"
    assert outcome(F(1, 2), None, None, F(1, 2)) == "tie"
    assert outcome(F(1, 2), F(1, 4), F(3, 4), F(1, 2)) == "depends"
    assert outcome(F(1, 2), F(2, 5), F(3, 5), F(1, 3)) == "win"          # every optimum better


def test_holm_testable():
    assert not holm_testable(7, 5, 0.05)          # 10/128 > 0.05: precision on the 7 logs of [1]
    assert holm_testable(8, 5, 0.05)              # 10/256 < 0.05
    assert holm_testable(13, 5, 0.05) and not holm_testable(0, 5, 0.05) and not holm_testable(5, 0, 0.05)
    assert not holm_testable(5, 1, F(1, 20))      # 2/32 > 1/20


def test_equal_budget_stats():
    rows = [{"dataset": f"L{i}", "family": fam, "exact": {"fitness": F(60 + i, 100), "p_ent": None},
             "heuristic": {"fitness": F(50, 100), "p_ent": 0.5}, "exact_lo": {}, "exact_hi": {}}
            for i in range(9) for fam in ("G", "TWE")]
    rows[0]["exact"]["fitness"] = F(50, 100)                                  # a tie for G
    rows[1]["exact_lo"] = {"fitness": F(40, 100)}                             # TWE on L0 depends on the optimum
    rows[1]["exact_hi"] = {"fitness": F(70, 100)}
    s = equal_budget_stats(rows, families=("G", "TWE"))
    g, t = s["fitness"]["families"]["G"], s["fitness"]["families"]["TWE"]
    assert (g["n"], g["wins"], g["ties"], g["losses"]) == (9, 8, 1, 0)
    assert (t["wins"], t["depends_on_optimum"]) == (9, 1)
    assert g["median_difference"] == F(14, 100) and t["median_difference"] == F(14, 100)
    assert g["tested"] and t["tested"]                                        # 4/512 < 0.05
    assert t["p"] == signed_rank([F(60 + i, 100) for i in range(9)], [F(1, 2)] * 9).p_value
    assert t["p_holm"] == max(min(1, 2 * min(g["p"], t["p"])), max(g["p"], t["p"]))
    assert s["fitness"]["all"] == {"n": 18, "wins": 17, "ties": 1, "losses": 0, "depends_on_optimum": 1}
    assert s["p_ent"]["families"]["G"]["n"] == 0 and not s["p_ent"]["families"]["G"]["tested"]


def test_equal_budget_untestable_is_descriptive():
    fams = ("G", "TWE", "TWE+G", "SMf", "SMf+G")
    rows = [{"dataset": f"L{i}", "family": f, "exact": {"p_ent": 0.8}, "heuristic": {"p_ent": 0.7},
             "exact_lo": {}, "exact_hi": {}} for i in range(7) for f in fams]
    s = equal_budget_stats(rows, ("p_ent",), families=fams)["p_ent"]
    smf = s["families"]["SMf"]
    assert smf["n"] == 7 and not smf["tested"] and smf["p"] is None and smf["p_holm"] is None and smf["wins"] == 7
    one = equal_budget_stats(rows[3::5], ("p_ent",), families=fams)["p_ent"]["families"]["SMf"]
    assert one["n"] == 7 and one["tested"]          # one family: 2/128 < 0.05


def test_decomposition_and_gain():
    rows = [{"dataset": "A", "family": "G", "f_ref": F(9, 10), "f_opt": F(8, 10), "f_heur": F(5, 10)},
            {"dataset": "A", "family": "TWE", "f_ref": F(9, 10), "f_opt": F(95, 100), "f_heur": F(9, 10)},
            {"dataset": "B", "family": "G", "f_ref": None, "f_opt": F(1, 2), "f_heur": F(1, 2)}]
    d = decomposition(rows)
    assert [(c["budget_shift"], c["selection"], c["total"]) for c in d["rows"]] == [
        (F(1, 10), F(3, 10), F(4, 10)), (F(-5, 100), F(5, 100), F(0))]
    assert d["groups"]["greedy"]["selection"] == {"n": 1, "mean": F(3, 10), "median": F(3, 10)}
    assert d["groups"]["all"]["total"]["mean"] == F(2, 10)
    assert d["families"]["TWE"]["budget_shift"]["mean"] == F(-5, 100) and d["families"]["SMf"]["total"]["n"] == 0
    g = paired_gain({"A": F(9, 10), "B": F(8, 10), "C": None}, {"A": F(5, 10), "B": F(8, 10), "C": F(1, 2)})
    assert (g["n"], g["wins"], g["ties"], g["median"]) == (2, 1, 1, F(2, 10))
    assert paired_gain({}, {}) == {"n": 0}


def test_dominance():
    fam = ("G", "TWE")
    models = {"A": {"G": {"k": 10, "fitness": F(1, 2), "p_ent": 0.9}, "TWE": {"k": 12, "fitness": F(8, 10), "p_ent": 0.9},
                    "OM": {"k": 8, "fitness": F(4, 10), "p_ent": 0.5},
                    "OKnee3": {"k": 10, "fitness": F(6, 10), "p_ent": 0.9}},
              "B": {"G": {"k": 10, "fitness": F(1, 2), "p_ent": None}, "TWE": {"k": 12, "fitness": F(1, 2), "p_ent": 0.5},
                    "OM": {"k": 8, "fitness": F(6, 10), "p_ent": 0.4}}}
    d = dominance(models, fam)
    assert d["left_out"] == ["B"] and d["n"] == 2 and d["dominated"] == 1 and d["precision"]
    assert d["cases"][0] == {"dataset": "A", "family": "G", "dominated": True, "by": ["OKnee3"]}
    assert d["share"] == F(1, 2) and d["by_family"] == {"G": 1, "TWE": 0}
    # on size and fitness only: log B counts, and OM dominates both of its heuristics
    f = dominance(models, fam, precision=False)
    assert f["left_out"] == [] and f["n"] == 4 and f["dominated"] == 3
    assert [c["by"] for c in f["cases"] if c["dataset"] == "B"] == [["OM"], ["OM"]]
    assert dominance(models, fam, exact_models=("OM",), precision=False)["dominated"] == 2


@pytest.mark.parametrize("alpha", [0.05, F(1, 20)])
def test_alpha_types(alpha):
    assert holm_testable(8, 5, alpha)
