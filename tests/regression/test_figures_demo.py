"""The figures on demo data (smoke test).

Data: ``data/figures_demo`` (see ``data/README.md``). Checks: every figure is written as PDF
and PNG, with TrueType fonts only and the same bytes on a second run; the numbers of the
companion CSV files equal those of the earlier figure scripts on the same data.
"""
from pathlib import Path

import pandas as pd
import pytest

from dfgx.figures import figure

DATA = Path(__file__).parent / "data" / "figures_demo"
quiet = []


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    out = tmp_path_factory.mktemp("figures")
    files = {
        "equal_budget": figure("equal_budget").make(DATA, out / "fig_equal_budget", report=quiet.append),
        "decomposition": figure("decomposition").make(DATA, out / "fig_decomposition", report=quiet.append),
        "pareto_grid": figure("pareto_grid").make(DATA, out / "fig_pareto_grid", report=quiet.append),
        "knee_box": figure("knee_box").make(DATA, out / "fig_knee_box", report=quiet.append),
    }
    return out, files


def test_files(made):
    out, _ = made
    for name in ("fig_equal_budget", "fig_decomposition", "fig_knee_box", "fig_pareto_grid"):
        pdf, png = out / f"{name}.pdf", out / f"{name}.png"
        assert pdf.stat().st_size > 5000 and png.stat().st_size > 5000
        data = pdf.read_bytes()
        assert b"/Type3" not in data and (b"/TrueType" in data or b"/CIDFontType2" in data)   # TrueType fonts
        assert b"/CreationDate" not in data
    assert (out / "fig_equal_budget_stats.csv").exists() and (out / "fig_decomposition_components.csv").exists()
    assert (out / "fig_knee_box_stats.csv").exists()
    assert any("BPIC_2017" in m and "equal-budget" in m for m in quiet)      # missing rows are reported


def test_same_bytes_on_a_second_run(made, tmp_path):
    out, _ = made
    figure("pareto_grid").make(DATA, tmp_path / "fig_pareto_grid", report=quiet.append)
    assert (tmp_path / "fig_pareto_grid.pdf").read_bytes() == (out / "fig_pareto_grid.pdf").read_bytes()


def test_numbers_equal_the_earlier_scripts(made):
    out, _ = made
    st = pd.read_csv(out / "fig_equal_budget_stats.csv").set_index(["family", "metric"])
    # the earlier figure script on the same data: n, wins, losses and medians per family and metric
    assert st.loc[("G", "fit"), ["n", "wins", "losses", "ties"]].tolist() == [7, 5, 1, 1]
    assert st.loc[("G", "fit"), "median_pp"] == pytest.approx(3.83, abs=1e-6)
    assert st.loc[("TWE", "pent"), "median_pp"] == pytest.approx(-1.05, abs=1e-6)
    assert st.loc[("G", "pent"), "depends_on_optimum"] == 0 and st.loc[("G", "fit"), "depends_on_optimum"] == 1
    assert not st["tested"].any()                       # 7 logs: descriptive
    comp = pd.read_csv(out / "fig_decomposition_components.csv").dropna(subset=["total_pp"])
    means = comp.groupby("family")[["selection_pp", "budget_shift_pp"]].mean().round(2)
    assert means.loc["G"].tolist() == [15.91, -0.99] and means.loc["SMf"].tolist() == [4.26, -6.61]
    assert comp.groupby("family").size().eq(4).all()
    k_star = pd.read_csv(DATA / "datasets.csv").set_index("dataset")["k_star"]
    assert (comp["k_star"] == comp["dataset"].map(k_star)).all()                 # k_star from datasets.csv


def test_one_family_and_precision(tmp_path):
    figure("equal_budget").make(DATA, tmp_path / "one", families=["SMf"], report=quiet.append)
    figure("decomposition").make(DATA, tmp_path / "pent", families=["G"], metric="p_ent", report=quiet.append)
    assert (tmp_path / "one.pdf").exists() and (tmp_path / "pent.pdf").exists()
