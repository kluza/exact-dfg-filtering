"""Tables and macros (dfgx.report): formats, cells, round trip, generators on small inputs."""
import json
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from dfgx.frontier import FrontInfo
from dfgx.report import Cells, RoundTripError, check, dumps, fmt, loads, lookup, macros, problems, stray_digits, write
from dfgx.report.cells import Record
from dfgx.report.latex import escape
from dfgx.report.roundtrip import check_record
from dfgx.report.tables import optima, pareto
from dfgx.report.tables.common import describe, quantile
from dfgx.stats import knee_comparisons

F = Fraction


# --- formats ------------------------------------------------------------------------------------

def test_integer_and_groups():
    assert [fmt.integer(n) for n in (0, 7, 999, 1000, 4124, 1050031, -2500)] == \
        ["0", "7", "999", r"1\,000", r"4\,124", r"1\,050\,031", r"$-2\,500$"]
    with pytest.raises(ValueError):
        fmt.integer(F(1, 2))
    with pytest.raises(TypeError):
        fmt.integer(True)


def test_decimal_rounds_half_up_on_the_exact_value():
    assert fmt.decimal(F(625, 100), 1) == "6.3"                 # 6.25 -> 6.3 (not 6.2)
    assert fmt.decimal(F(2675, 1000), 2) == "2.68"
    assert fmt.decimal(2.675, 2) == "2.67"                       # the float is 2.67499999...
    assert fmt.decimal(F(7, 6), 3) == "1.167" and fmt.decimal(1234.5, 0) == r"1\,235"
    assert fmt.decimal(-0.004, 2) == "0.00" and fmt.decimal(-0.006, 2) == "$-0.01$"
    with pytest.raises(ValueError):
        fmt.decimal(float("nan"), 2)


def test_signed_percent_pp_pvalue():
    assert (fmt.signed(3), fmt.signed(-5), fmt.signed(0), fmt.signed(F(-1, 1000), 2)) == ("$+3$", "$-5$", "0", "0.00")
    assert fmt.percent(F(349, 10000), 2) == r"3.49\%" and fmt.percent(F(1, 16), 1, sign=True) == r"$+6.3$\%"
    assert fmt.percent(1, 0) == r"100\%"
    assert fmt.pp(F(143, 1000)) == "$+14.3$" and fmt.pp(-0.0583) == "$-5.8$"
    assert [fmt.pvalue(p) for p in (1, F(5, 8), 0.0171, F(35, 2048), 0.001, F(1, 4096), 9.96e-5, 0)] == \
        ["1.0", "0.63", "0.017", "0.017", "0.0010", r"$2.4 \times 10^{-4}$", r"$1.0 \times 10^{-4}$", "0"]
    # the form follows the rounded value: no "1.0 x 10^-3" next to "0.0010"
    assert [fmt.pvalue(p) for p in (0.000996, 0.0996)] == ["0.0010", "0.10"]
    assert [fmt.significant(x) for x in (68.9, F(21, 100), 0.019, 1234.5, 9.96, 0)] == \
        ["69", "0.21", "0.019", r"1\,235", "10", "0"]
    with pytest.raises(ValueError):
        fmt.pvalue(1.5)


@pytest.mark.parametrize("text, value", [("4\\,124", 4124), ("$-5.8$", Decimal("-5.8")), ("3.49\\%", Decimal("0.0349")),
                                         ("$2.4 \\times 10^{-4}$", Decimal("0.00024")), ("$+6.3$\\%", Decimal("0.063"))])
def test_parse(text, value):
    assert fmt.parse(text) == value
    with pytest.raises(ValueError):
        fmt.parse("abc")


# --- cells, records, JSON -------------------------------------------------------------------------

def test_cells_and_codec():
    data = {"rows": [{"k": 5, "w": F(1, 3), "x": None}], "name": "BPIC 2012"}
    assert lookup(data, "rows/0/w") == F(1, 3)
    with pytest.raises(KeyError):
        lookup(data, "rows/0/nope")
    c = Cells(data)
    assert c.num("rows/0/w", places=2) == "0.33" and c.num("rows/0/x") == "---" and c.lit("BPIC 2012") == "BPIC 2012"
    assert [r.kind for r in c.records] == ["decimal", "missing", "literal"]
    t = Cells(data, template=True)
    assert t.num("rows/0/k", "integer") == "⟦0⟧"
    assert loads(dumps(data)) == data and '"fraction": "1/3"' in dumps(data)
    with pytest.raises(ValueError):
        dumps({"x": float("inf")})
    assert escape("SMf & TWE_1 50%") == r"SMf \& TWE\_1 50\%"


def test_check_record():
    assert check_record(Record("decimal", "1.17", "c", F(7, 6), {"places": 2})) is None
    assert "not the value" in check_record(Record("decimal", "1.16", "c", F(7, 6), {"places": 2}))
    assert check_record(Record("pp", "$+14.3$", "d", 0.143, {"places": 1})) is None
    assert check_record(Record("integer", r"$\geq$\,11", "n", 11, {"prefix": r"$\geq$\,"})) is None


class Gen:
    FILE = "t"

    def __init__(self, stray=False):
        self.stray = stray

    def render(self, c):
        body = c.num("a", "integer") + " & " + c.lit("BPIC 2012") + r" \multicolumn{3}{c}{x} \cmidrule(lr){2-3}"
        return "% gen 2026\n" + body + (" 13" if self.stray else "") + "\n"


def test_round_trip(tmp_path):
    assert problems(Gen(), {"a": 4124}) == []
    assert stray_digits("x ⟦0⟧ \\multicolumn{3}{c} 42") and not stray_digits("x ⟦0⟧ \\multicolumn{3}{c}")
    with pytest.raises(RoundTripError, match="digits outside cells"):
        write(Gen(stray=True), {"a": 1}, tmp_path)
    tex, js = write(Gen(), {"a": 4124}, tmp_path)
    assert tex.read_text().startswith("% gen") and json.loads(js.read_text()) == {"a": 4124}
    assert check(Gen(), tmp_path) == []
    tex.write_text(tex.read_text().replace(r"4\,124", r"4\,125"))          # edited by hand
    assert "differs" in check(Gen(), tmp_path)[0]
    write(Gen(), {"a": 4124}, tmp_path)
    js.write_text(json.dumps({"a": 4125}))                                   # data changed, table not
    assert check(Gen(), tmp_path)


# --- generators ----------------------------------------------------------------------------------

FACTS = {"example-01": dict(n_activities=10, n_vertices=12, n_edges_with_loops=22, n_self_loops=0, n_edges=22, w_full=119),
         "BPIC-2012": dict(n_activities=24, n_vertices=26, n_edges_with_loops=137, n_self_loops=7, n_edges=130,
                           w_full=169511)}


def test_optima_table(tmp_path):
    heur = {"BPIC-2012": {"G": 26, "TWE": 36, "TWE+G": 33, "SMf": 38, "SMf+G": 33}}
    kmin = {"BPIC-2012": {"k_min": 26, "w_star": 80585, "n_optima": 10, "optima_complete": "False"}}
    d = optima.data(FACTS, heur, kmin)
    r = d["rows"][0]
    assert r["gap"] == 0 and r["gap_rel"] == 0 and r["optima"] == {"value": 10, "complete": False}
    write(optima, d, tmp_path)
    tex = (tmp_path / "table_optima_comparison.tex").read_text()
    assert r"26 & 36" in tex and r"$>$\,10 & 0 & 0\% \\" in tex and "Time (ms)" not in tex
    assert "time limit" not in tex                                      # ten found and one more: more than ten
    kmin["BPIC-2012"]["n_optima"] = 7                                   # stopped by the time limit: a lower bound
    tex7 = optima.render(Cells(optima.data(FACTS, heur, kmin)))
    assert r"$\geq$\,7 & 0 & 0\% \\" in tex7 and "time limit reached" in tex7
    kmin["BPIC-2012"].update(n_optima=10, optima_complete=True)
    tex10 = optima.render(Cells(optima.data(FACTS, heur, kmin)))
    assert r"$>$\," not in tex10 and r"$\geq$\," not in tex10
    with pytest.raises(ValueError):
        optima.data(FACTS, {"BPIC-2012": dict(heur["BPIC-2012"], G=25)}, kmin)
    heur["BPIC-2012"]["G"] = 33
    assert optima.data(FACTS, heur, kmin)["rows"][0]["gap_rel"] == F(7, 26)


def test_quantiles_and_describe():
    rng = np.random.default_rng(3)
    for n in (2, 5, 13):
        xs = [F(int(v), 7) for v in rng.integers(0, 100, n)]
        for q in (F(1, 4), F(1, 2), F(3, 4)):
            assert float(quantile(xs, q)) == pytest.approx(np.quantile([float(x) for x in xs], float(q)))
    d = describe([1, 2, 3, 4])
    assert (d["mean"], d["median"], d["q1"], d["q3"]) == (F(5, 2), F(5, 2), F(7, 4), F(13, 4))
    assert d["sd"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))


def toy_fronts():
    out = []
    for i, (name, V) in enumerate((("Logboek-3-casus-UWI", 10), ("BPIC-2012", 11), ("BPIC-2017-Application-log", 12),
                                   ("BPIC-2018", 13))):
        ks = tuple(range(10, 31))
        gains = [50, 40, 30, 20 + i, 10, 9, 8, 7, 6, 5, 4, 3, 2, 2, 1, 1, 1, 1, 1, 1]
        Ws = [100]
        for g in gains:
            Ws.append(Ws[-1] + g)
        out.append(FrontInfo(name, V, 40, 1000, ks, tuple(Ws)))
    return out


def test_pareto_and_macros(tmp_path):
    fr = toy_fronts()
    times = {f.name: {k: 0.01 * (k - 9) for k in f.ks} for f in fr}
    pd_ = pareto.data(fr, times)
    assert pd_["n_real"] == 4 and pd_["points_real"] == sum(r["points"] for r in pd_["rows"])
    assert pd_["rows"][0]["cov_min"] == F(100, 1000) and pd_["summary"]["dk"]["n"] == 4
    r = pd_["rows"][0]
    assert r["time"] == pytest.approx(sum(0.01 * (k - 9) for k in range(r["k_min"], r["k_max"] + 1)))
    assert 0 < r["prominence"] <= 1 and r["position"] == F(r["k_star"] - r["k_min"], r["k_max"] - r["k_min"])
    assert pareto.data(fr)["rows"][0]["time"] is None                          # no solve times
    write(pareto, pd_, tmp_path)
    assert check(pareto, tmp_path) == []
    md = macros.data(macros.fronts(pd_), macros.frontier_time(pd_))
    write(macros, md, tmp_path)
    text = (tmp_path / "numbers.tex").read_text()
    assert check(macros, tmp_path) == [] and text.count(r"\newcommand") == len(md["macros"])
    assert md["macros"]["CovKneeMax"]["value"] == max(r["cov_star"] for r in pd_["rows"] if r["group"] == "real")
    assert md["macros"]["FrontWindowTotalUti"]["value"] == pd_["rows"][0]["time"]
    assert "FrontSolveSmallMax" in md["macros"]
    picked = macros.select(md, ["CovKneeMax", "FrontMedianDk", "FrontNotComputed"])
    assert list(picked["macros"]) == ["CovKneeMax", "FrontMedianDk"]
    with pytest.raises(ValueError):
        macros.select(md, ["FrontMedianDk", "FrontMedianDk"])
    with pytest.raises(ValueError):
        macros.select(md, ["front_dk"])


def test_macro_names_and_comparisons(tmp_path):
    m = macros.MacroSet()
    for bad in ("frontDk", "Front1", "Front_Dk"):
        with pytest.raises(ValueError):
            m.add(bad, 1)
    m.add("FrontDk", 1)
    with pytest.raises(ValueError):
        m.add("FrontDk", 2)
    with pytest.raises(ValueError):
        macros.data(m, m)
    rng = np.random.default_rng(1)
    table = {f"log{i}": {"OKnee3": F(int(70 + rng.integers(0, 20)), 100),
                         **{h: F(int(50 + rng.integers(0, 30)), 100) for h in ("G", "TWE", "TWE+G", "SMf", "SMf+G")}}
             for i in range(13)}
    out = knee_comparisons(table, "fitness", n_boot=200)
    ms = macros.comparisons(out, "Fit")
    names = set(ms.macros)
    assert {"FitOKneeThreeFriedmanChi", "FitOKneeThreeRankSMfG", "FitOKneeThreevsTWEGPHolm", "FitOKneeThreevsGWins",
            "FitOKneeThreevsSMfRLow", "FitPHolmMin"} <= names
    assert ms.macros["FitOKneeThreevsGPHolm"]["value"] == F(next(c for c in out["analyses"]["OKnee3"]["comparisons"]
                                                            if c["model"] == "G")["p_holm_exact"])
    write(macros, macros.data(ms), tmp_path)
    assert check(macros, tmp_path) == []
    prec = macros.comparisons(knee_comparisons(table, "precision", tests="none", n_boot=100), "Prec")
    assert not any("Friedman" in n or n.endswith("P") or "PHolm" in n for n in prec.macros)
