"""Statistics (dfgx.stats): agreement with SciPy, ties by hand, Holm, bootstrap, the two analyses."""
import json
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats as sps

from dfgx.stats import (analysis, bootstrap_indices, complete_blocks, knee_comparisons, exact, friedman, holm, median, midranks,
                        nemenyi_cd, null_counts, paired_bootstrap, paired_summary, rank_biserial, signed_rank,
                        write_json)
from dfgx.stats.bootstrap import _rank_biserial_rows

F = Fraction


# --- exact numbers and ranks -------------------------------------------------------------------

def test_exact_and_midranks():
    assert exact(0.1) == F(3602879701896397, 36028797018963968) and exact(F(1, 3)) == F(1, 3)
    assert exact(np.float64(0.5)) == F(1, 2) and exact(np.int64(3)) == 3
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            exact(bad)
    with pytest.raises(TypeError):
        exact(True)
    assert midranks([F(5), F(1), F(5), F(3), F(5)]) == [4, 1, 4, 2, 4]
    assert midranks([F(2), F(2), F(1)]) == [F(5, 2), F(5, 2), 1]
    assert median([F(3), F(1), F(2), F(10)]) == F(5, 2) and median([F(7)]) == 7


# --- signed-rank test ----------------------------------------------------------------------------

def test_signed_rank_with_ties_and_a_zero_by_hand():
    # d = 0, 1, 1, -2, 3: zero dropped; |d| ranks 1.5, 1.5, 3, 4; T+ = 7, T- = 3.
    # Doubled ranks {3, 3, 6, 8}: subset sums >= 14 are 14, 14, 17, 17, 20 (5 of 16),
    # sums <= 14 are 13 of 16, so p(two-sided) = 2 * 5/16 = 5/8.
    r = signed_rank([0, 1, 1, -2, 3])
    assert (r.n_pairs, r.n_zero, r.n, r.t_plus, r.t_minus, r.has_ties) == (5, 1, 4, 7, 3, True)
    assert r.statistic == 3 and r.p_value == F(5, 8)
    assert signed_rank([0, 1, 1, -2, 3], alternative="greater").p_value == F(5, 16)
    assert signed_rank([0, 1, 1, -2, 3], alternative="less").p_value == F(13, 16)
    assert signed_rank([0, 1, 1, -2, 3], alternative="greater").statistic == 7
    assert r.rank_biserial == F(2, 5) == rank_biserial([1, 2, 2, 0, 4], [1, 1, 1, 2, 1])
    assert null_counts([3, 3, 6, 8]) == [1, 0, 0, 2, 0, 0, 2, 0, 1, 2, 0, 2, 1, 0, 2, 0, 0, 2, 0, 0, 1]


def test_signed_rank_extremes():
    r = signed_rank(list(range(1, 14)))                         # 13 of 13 positive
    assert r.p_value == F(2, 2 ** 13) and r.statistic == 0 and r.rank_biserial == 1
    z = signed_rank([0, 0, 0])
    assert (z.n, z.p_value, z.rank_biserial) == (0, 1, None)
    with pytest.raises(ValueError):
        signed_rank([1, 2], [1])
    with pytest.raises(ValueError):
        signed_rank([1, 2], alternative="two")


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_signed_rank_equals_scipy_exact_without_ties(seed, alternative):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 26))
    x, y = rng.normal(0.3, 1, n), rng.normal(0, 1, n)
    ours = signed_rank(x, y, alternative)
    ref = sps.wilcoxon(x, y, alternative=alternative, method="exact")
    assert not ours.has_ties and ours.n_zero == 0
    assert float(ours.statistic) == ref.statistic
    assert float(ours.p_value) == pytest.approx(ref.pvalue, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_signed_rank_equals_scipy_permutation_with_ties_and_zeros(seed, alternative):
    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(4, 14))                                 # SciPy enumerates all 2^n signs for n <= 13
    d = rng.integers(-3, 4, n).astype(float)                     # many ties and zeros
    if not d.any():
        d[0] = 1.0
    ours = signed_rank(d, alternative=alternative)
    ref = sps.wilcoxon(d, alternative=alternative, method=sps.PermutationMethod(n_resamples=10 ** 6))
    assert float(ours.statistic) == ref.statistic
    assert float(ours.p_value) == pytest.approx(ref.pvalue, rel=1e-12)


def test_scipy_exact_is_not_exact_with_ties():
    d = [1, 1, -2, 3, 3, 3, -1, 2, 2]
    ours = signed_rank(d)
    perm = sps.wilcoxon(d, method=sps.PermutationMethod(n_resamples=10 ** 6))
    assert float(ours.p_value) == pytest.approx(perm.pvalue, rel=1e-12)
    assert float(ours.p_value) != pytest.approx(sps.wilcoxon(d, method="exact").pvalue, rel=1e-6)


def test_signed_rank_beyond_scipy_enumeration():
    d = [(-1) ** i * (i // 3 + 1) for i in range(40)] + [5] * 10 + [0, 0]   # n = 50 with ties
    r = signed_rank(d)
    assert r.n == 50 and r.has_ties and 0 < r.p_value < 1
    ref = sps.wilcoxon(d, method="asymptotic", correction=False)
    assert float(r.p_value) == pytest.approx(ref.pvalue, abs=0.01)  # normal approximation is close


# --- Holm ----------------------------------------------------------------------------------------

def test_holm_known_example():
    p = [F(1, 100), F(4, 100), F(3, 100), F(5, 1000)]
    # sorted: 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> 0.06 (monotone)
    assert holm(p) == [F(3, 100), F(6, 100), F(6, 100), F(2, 100)]
    assert holm({"a": 0.5, "b": 0.6}) == {"a": 1, "b": 1}
    assert holm({"a": F(1, 10)}) == {"a": F(1, 10)}
    assert holm([F(1, 20), F(1, 20)]) == [F(1, 10), F(1, 10)]
    assert holm([]) == []
    with pytest.raises(ValueError):
        holm([1.5])


def test_holm_equals_the_textbook_procedure():
    rng = np.random.default_rng(7)
    for _ in range(50):
        p = [F(int(v), 1000) for v in rng.integers(0, 1001, int(rng.integers(1, 11)))]
        adj = holm(p)
        for alpha in (F(1, 100), F(5, 100), F(1, 10)):
            order = sorted(range(len(p)), key=lambda i: p[i])
            rejected = set()
            for pos, i in enumerate(order):                     # step-down: stop at the first failure
                if p[i] > alpha / (len(p) - pos):
                    break
                rejected.add(i)
            assert rejected == {i for i in range(len(p)) if adj[i] <= alpha}


# --- Friedman ------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(10))
def test_friedman_equals_scipy(seed):
    rng = np.random.default_rng(seed)
    n, k = int(rng.integers(3, 15)), int(rng.integers(3, 8))
    data = rng.integers(0, 5, (n, k)).astype(float) / 4          # with ties
    data[0] = 0.5                                                # one block all tied
    ours = friedman(data)
    ref = sps.friedmanchisquare(*data.T)
    assert float(ours.statistic) == pytest.approx(ref.statistic, rel=1e-12)
    assert ours.p_value == pytest.approx(ref.pvalue, rel=1e-9)
    ranks_low_best = np.array([sps.rankdata(row) for row in data]).mean(axis=0)
    assert [float(r) for r in friedman(data, higher_is_better=False).mean_ranks] == pytest.approx(ranks_low_best)
    assert [float(r) for r in ours.mean_ranks] == pytest.approx(k + 1 - ranks_low_best)
    chi = float(ours.statistic)
    f = (n - 1) * chi / (n * (k - 1) - chi)
    assert ours.iman_davenport == pytest.approx(f) and ours.iman_davenport_df == (k - 1, (k - 1) * (n - 1))
    assert ours.iman_davenport_p == pytest.approx(sps.f.sf(f, k - 1, (k - 1) * (n - 1)))
    assert float(ours.kendall_w) == pytest.approx(chi / (n * (k - 1)))


def test_friedman_edge_cases():
    tied = friedman([[1, 1, 1], [2, 2, 2]])
    assert tied.statistic is None and tied.p_value is None and tied.mean_ranks == (2, 2, 2)
    perfect = friedman([[3, 2, 1], [30, 20, 10], [0.3, 0.2, 0.1]])
    assert perfect.mean_ranks == (1, 2, 3) and perfect.kendall_w == 1
    assert perfect.iman_davenport == math.inf and perfect.iman_davenport_p == 0
    for bad in ([[1, 2]], [[1, 2], [1, 2, 3]], [[1], [2]]):
        with pytest.raises(ValueError):
            friedman(bad)


def test_nemenyi_q_matches_demsar_table():
    table = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
    for k, q in table.items():
        assert nemenyi_cd(k, 13)[0] == pytest.approx(q, abs=1.5e-3)
    q, cd = nemenyi_cd(6, 13)
    assert cd == pytest.approx(q * math.sqrt(6 * 7 / (6 * 13)))


# --- effect sizes and bootstrap ------------------------------------------------------------------

def test_paired_summary():
    s = paired_summary([F(1, 2), 3, 2, 1], [F(1, 4), 3, 5, 0])
    assert (s.n, s.wins, s.ties, s.losses) == (4, 2, 1, 1)
    assert (s.median_difference, s.mean_difference, s.min_difference, s.max_difference) == (F(1, 8), F(-7, 16), -3, 1)
    lower = paired_summary([F(1, 2), 3, 2, 1], [F(1, 4), 3, 5, 0], higher_is_better=False)
    assert (lower.wins, lower.losses) == (1, 2)


def test_bootstrap_stream_is_fixed():
    # NumPy's legacy RandomState stream does not change between versions (NEP 19)
    assert bootstrap_indices(13, 2, 42).tolist() == [[6, 3, 12, 10, 7, 12, 4, 6, 9, 2, 6, 10, 10],
                                                     [7, 4, 3, 7, 7, 2, 5, 4, 1, 7, 11, 5, 1]]


def test_vectorised_rank_biserial_equals_the_exact_one():
    d = [F(0), F(1, 3), F(1, 3), F(-1, 2), F(2), F(-2), F(0), F(5, 7), F(-1, 3)]
    distinct = sorted({abs(v) for v in d if v})
    keys = np.array([0 if v == 0 else distinct.index(abs(v)) + 1 for v in d])
    signs = np.array([(v > 0) - (v < 0) for v in d])
    idx = bootstrap_indices(len(d), 300, 3)
    r = _rank_biserial_rows(keys[idx], signs[idx])
    for row, value in zip(idx, r):
        exact_r = signed_rank([d[i] for i in row]).rank_biserial
        assert (math.isnan(value) and exact_r is None) or value == pytest.approx(float(exact_r), abs=1e-15)


def test_paired_bootstrap():
    x, y = [0.9, 0.8, 0.7, 0.75, 0.6, 0.65, 0.95], [0.85, 0.82, 0.6, 0.75, 0.5, 0.61, 0.9]
    a, b = paired_bootstrap(x, y, 2000, 5), paired_bootstrap(x, y, 2000, 5)
    assert a == b
    md, rb = a["median_difference"], a["rank_biserial"]
    assert md.estimate == pytest.approx(0.05) and md.low <= md.estimate <= md.high
    assert rb.estimate == pytest.approx(float(rank_biserial(x, y))) and -1 <= rb.low <= rb.high <= 1
    assert rb.n_undefined == sum(all(x[i] == y[i] for i in row) for row in bootstrap_indices(7, 2000, 5))
    wins = paired_bootstrap([2, 3, 4], [1, 1, 1], 500)
    assert (wins["rank_biserial"].low, wins["rank_biserial"].high) == (1.0, 1.0)
    none = paired_bootstrap([1, 2], [1, 2], 100)["rank_biserial"]
    assert none.estimate is None and none.low is None and none.n_undefined == 100


# --- the analyses (one control per reference model; the article has OKnee3) -------------------

def table_13():
    rng = np.random.default_rng(11)
    t = {}
    for i in range(13):
        base = rng.uniform(0.3, 0.8)
        t[f"log{i}"] = {"OK": F(round((base + 0.10) * 1000), 1000), "OR": F(round((base + 0.12) * 1000), 1000),
                        "OM": base - 0.2, "G": base, "TWE": base + rng.uniform(-0.05, 0.1),
                        "TWE+G": base + 0.01, "SMf": base + rng.uniform(-0.05, 0.1), "SMf+G": base}
    return t


def test_comparisons_fitness_layout(tmp_path):
    t = table_13()
    out = knee_comparisons(t, "fitness", controls=("OK", "OR"), n_boot=500)
    ok = out["analyses"]["OK"]
    assert ok["models"] == ["OK", "G", "TWE", "TWE+G", "SMf", "SMf+G"] and len(ok["logs"]) == 13
    ref = sps.friedmanchisquare(*[[float(t[g][m]) for g in t] for m in ok["models"]])
    assert ok["friedman"]["chi2"] == pytest.approx(ref.statistic) and ok["friedman"]["df"] == 5
    assert ok["friedman"]["mean_ranks"]["OK"] == 1.0                         # OK beats every heuristic
    comps = {c["model"]: c for c in ok["comparisons"]}
    assert comps["G"]["wins"] == 13 and comps["G"]["wilcoxon"]["p_exact"] == "1/4096"
    assert comps["G"]["p_holm_exact"] == "5/4096" and comps["G"]["reject_holm"] is True
    assert comps["G"]["rank_biserial"] == 1.0 and comps["G"]["bootstrap"]["rank_biserial"]["low"] == 1.0
    assert out["holm_all"]["m"] == 10 and out["holm_all"]["conclusions_unchanged"] in (True, False)
    for row in out["holm_all"]["comparisons"]:
        assert row["p_holm_all"] >= row["p_holm_family"] >= row["p"]
    assert out["between_controls"]["control"] == "OK" and out["between_controls"]["model"] == "OR"
    assert out["between_controls"]["losses"] == 13 and "wilcoxon" not in out["between_controls"]
    assert "OM" not in out["data"]["log0"] and out["settings"]["bootstrap"]["n_boot"] == 500
    p = write_json(out, tmp_path / "s11" / "fitness.json")
    assert json.loads(p.read_text()) == json.loads(json.dumps(out)) and not list(p.parent.glob("*.tmp"))
    # one control (the article: the knee model): no check over controls, nothing to compare it with
    knee = {g: dict({m: v for m, v in row.items() if m not in ("OK", "OR")}, OKnee3=row["OK"]) for g, row in t.items()}
    one = knee_comparisons(knee, "fitness", n_boot=200)
    assert list(one["analyses"]) == ["OKnee3"] and "holm_all" not in one and "between_controls" not in one
    assert {c["model"]: c["p_holm_exact"] for c in one["analyses"]["OKnee3"]["comparisons"]}["G"] == "5/4096"


def test_comparisons_precision_description_only():
    t = table_13()
    for g in list(t)[7:]:
        t[g]["TWE"] = None                                       # Entropia result missing
    del t["log6"]["SMf"]
    out = knee_comparisons(t, "precision", controls=("OK", "OR"), tests="none", n_boot=200)
    ok = out["analyses"]["OK"]
    assert len(ok["logs"]) == 6 and ok["excluded_logs"]["log6"] == ["SMf"]
    assert ok["excluded_logs"]["log12"] == ["TWE"] and "friedman" not in ok
    assert all("wilcoxon" not in c and "p_holm" not in c for c in ok["comparisons"])
    assert "holm_all" not in out and len(out["between_controls"]["logs"]) == 13
    assert out["data"]["log12"]["TWE"] is None
    fr = knee_comparisons(t, "precision", controls=("OK", "OR"), tests="friedman", bootstrap=False)
    assert fr["analyses"]["OR"]["friedman"]["n_logs"] == 6 and "bootstrap" not in fr["analyses"]["OR"]["comparisons"][0]
    with pytest.raises(ValueError):
        analysis(t, "OK", tests="some")


def test_complete_blocks_and_nemenyi_option():
    t = table_13()
    t["log3"]["G"] = None
    logs, excluded = complete_blocks(t, ("OK", "G"))
    assert "log3" not in logs and excluded == {"log3": ["G"]}
    a = analysis(t, "OR", nemenyi=True, bootstrap=False)
    assert a["friedman"]["n_logs"] == 12 and a["friedman"]["nemenyi"]["q"] == pytest.approx(2.850, abs=1e-3)
    empty = analysis({"a": {"OK": 1}}, "OK", bootstrap=False)
    assert empty["friedman"] is None and empty["comparisons"][0] == {"model": "G", "n": 0}
