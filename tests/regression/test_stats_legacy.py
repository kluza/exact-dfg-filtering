"""dfgx.stats on the legacy fitness table reproduces the statistics of the code before dfgx.

Golden data (see ``data/README.md``): ``stats_legacy_fitness.csv``, the 13 × 8 alignment
fitness values used by the statistics script of the code that preceded dfgx, and
``stats_legacy_result.json``, that script's output (Friedman on 7 models, Nemenyi CD, OR vs 5
models with Wilcoxon and Holm). That design (7 models, control OR, OM among the comparisons)
is not the one of the article; the check is
that the same numbers come out of the same values. Not reproduced on purpose: Cliff's delta
and its intervals (replaced by the rank-biserial correlation and a bootstrap over logs).
"""
import csv
import json
from fractions import Fraction
from pathlib import Path

import pytest
from scipy import stats as sps

from dfgx.stats import knee_comparisons, friedman, holm, nemenyi_cd, paired_summary, signed_rank

DATA = Path(__file__).parent / "data"
OLD = json.loads((DATA / "stats_legacy_result.json").read_text())
NAMES = {"Optimal Minimal": "OM", "Optimal Kappa": "OK", "Optimal Rho": "OR", "Heuristic Greedy": "G",
         "Heuristic TWE": "TWE", "Heuristic TWE+G": "TWE+G", "Heuristic SMf": "SMf", "Heuristic SMf+G": "SMf+G"}
TABLE: dict[str, dict[str, float]] = {}
for r in csv.DictReader(open(DATA / "stats_legacy_fitness.csv", newline="")):
    TABLE.setdefault(r["dataset"], {})[NAMES[r["algorithm"]]] = float(r["fitness_legacy"])
SEVEN = ["Optimal Minimal", "Optimal Kappa", "Optimal Rho", "Heuristic TWE+G", "Heuristic SMf+G", "Heuristic TWE",
         "Heuristic SMf"]


def column(name):
    return [TABLE[g][NAMES[name]] for g in TABLE]


def test_table_is_complete():
    assert len(TABLE) == OLD["N_datasets"] == 13 and all(len(row) == 8 for row in TABLE.values())


def test_friedman_and_mean_ranks():
    res = friedman([[TABLE[g][NAMES[m]] for m in SEVEN] for g in TABLE])
    assert float(res.statistic) == pytest.approx(OLD["friedman_chi2"], rel=1e-13)
    assert res.p_value == pytest.approx(OLD["friedman_pvalue"], rel=1e-10)
    old_ranks = {r["Algorithm"]: r["Average_Rank"] for r in OLD["average_ranks"]}
    assert {m: float(r) for m, r in zip(SEVEN, res.mean_ranks)} == pytest.approx(old_ranks, abs=1e-15)
    assert res.mean_ranks[SEVEN.index("Heuristic SMf")] == Fraction(27, 13)


def test_nemenyi_cd():
    q, cd = nemenyi_cd(7, 13)
    # the old script used q = 2.9487 typed in; the studentized range gives 2.94832
    assert cd == pytest.approx(OLD["nemenyi_cd_005"] * q / 2.9487, rel=1e-12)
    assert cd == pytest.approx(OLD["nemenyi_cd_005"], abs=5e-4)


def test_wilcoxon_holm_and_median_differences():
    rows = OLD["pairwise_comparisons"]
    raw = {}
    for row in rows:
        other = row["comparison"].removeprefix("Optimal Rho vs ")
        res = signed_rank(column("Optimal Rho"), column(other))
        ref = sps.wilcoxon(column("Optimal Rho"), column(other))
        assert res.n_zero == 0 and not res.has_ties                       # so SciPy's exact p is exact
        assert float(res.statistic) == row["W_statistic"] == ref.statistic
        assert float(res.p_value) == row["p_raw"] == ref.pvalue             # dyadic, equal to the bit
        s = paired_summary(column("Optimal Rho"), column(other))
        assert float(s.median_difference) * 100 == pytest.approx(row["med_diff_pp"], rel=1e-14)
        raw[other] = res.p_value
    adj = holm(raw)
    for row in rows:
        assert float(adj[row["comparison"].removeprefix("Optimal Rho vs ")]) == row["p_holm"]


def test_comparisons_on_the_legacy_values():
    out = knee_comparisons(TABLE, "fitness", controls=("OK", "OR"), n_boot=1000)
    for control in ("OK", "OR"):
        a = out["analyses"][control]
        ref = sps.friedmanchisquare(*[[TABLE[g][m] for g in TABLE] for m in a["models"]])
        assert a["friedman"]["chi2"] == pytest.approx(ref.statistic, rel=1e-12)
        for c in a["comparisons"]:
            w = sps.wilcoxon([TABLE[g][control] for g in TABLE], [TABLE[g][c["model"]] for g in TABLE])
            assert c["wilcoxon"]["p"] == pytest.approx(w.pvalue, rel=1e-12)
    assert out["between_controls"]["n"] == 13
