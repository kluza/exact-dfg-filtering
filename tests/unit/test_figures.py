"""Figures (dfgx.figures): input checks, statistics behind the figures, label placement."""
import csv
import random
from pathlib import Path

import pandas as pd
import pytest

from dfgx.figures import check, figure, load, load_checked
from dfgx.figures.knee_box import differences
from dfgx.figures.knee_box import stats_table as box_stats
from dfgx.figures.decomposition import components
from dfgx.figures.equal_budget import deltas, stats_table
from dfgx.figures.inputs import InputError, quality
from dfgx.figures.pareto_grid import budget_labels, k_range, legend_handles, shown
from dfgx.stats import holm, signed_rank

FAMS = ["G", "TWE+G", "SMf+G", "TWE", "SMf"]


def write_inputs(d: Path, n_logs=13, seed=3, extra_opt_cols=False):
    rng = random.Random(seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "pareto").mkdir(exist_ok=True)
    ds, models, eqb = [], [], []
    for i in range(n_logs):
        name = f"L{i:02d}"
        ds.append([name, f"Log {i}", 10 + i, 10, 12, 15, 1000])
        front = {k: 400 + 40 * (k - 10) - (k - 10) ** 2 for k in range(10, 21)}
        with open(d / "pareto" / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["k", "W"])
            w.writerows(sorted(front.items()))
        base = rng.uniform(0.4, 0.8)
        for fam, k in zip(FAMS, (13, 13, 13, 15, 16)):
            fit = round(base + rng.uniform(-0.05, 0.05), 4)
            models.append([name, fam, k, front[k] - 30, fit, round(fit + 0.1, 4)])
            opt = round(fit + rng.uniform(-0.02, 0.1), 4)
            eqb.append([name, fam, k, 1, opt, opt, opt, round(opt + 0.1, 4), round(opt + 0.1, 4), round(opt + 0.1, 4)])
        for m, k in (("OPT_min", 10), ("OPT_knee", 12)):
            row = [name, m, k, front[k], round(base + 0.1, 4), ""]
            if extra_opt_cols:
                row += [2, round(base + 0.08, 4), round(base + 0.12, 4)]
            models.append(row)
    pd.DataFrame(ds, columns=["dataset", "label", "n_vertices", "k_min", "k_star", "k_max", "W_full"]).to_csv(
        d / "datasets.csv", index=False)
    cols = ["dataset", "model", "k", "W", "fitness", "p_ent"] + (["n_opt", "fitness_lo", "fitness_hi"]
                                                                 if extra_opt_cols else [])
    pd.DataFrame([r + [None] * (len(cols) - len(r)) for r in models], columns=cols).to_csv(d / "models.csv", index=False)
    pd.DataFrame(eqb, columns=["dataset", "family", "k", "n_opt", "fit_opt", "fit_opt_lo", "fit_opt_hi", "pent_opt",
                               "pent_opt_lo", "pent_opt_hi"]).to_csv(d / "equal_budget.csv", index=False)
    return d


def edit(path, fn):
    df = pd.read_csv(path)
    fn(df)
    df.to_csv(path, index=False)


def test_consistency_checks(tmp_path):
    d = write_inputs(tmp_path / "ok")
    assert check(load(d)) == ([], [])
    edit(d / "models.csv", lambda df: df.__setitem__("k", df["k"].where(~((df.dataset == "L00") & (df.model == "OPT_knee")), 13)))
    errors, _ = check(load(d))
    assert any("OPT_knee: k = 13, but k_star = 12" in e for e in errors)
    with pytest.raises(InputError):
        load_checked(d, report=lambda m: None)

    d = write_inputs(tmp_path / "w")
    edit(d / "models.csv", lambda df: df.__setitem__("W", df["W"].where(~((df.dataset == "L01") & (df.model == "OPT_min")), 1)))
    assert any("is not W*(10)" in e for e in check(load(d))[0])

    d = write_inputs(tmp_path / "above")
    edit(d / "models.csv", lambda df: df.__setitem__("W", df["W"].where(~((df.dataset == "L02") & (df.model == "G")), 10 ** 6)))
    edit(d / "equal_budget.csv", lambda df: df.drop(df[(df.dataset == "L03") & (df.family == "SMf")].index, inplace=True))
    errors, warnings = check(load(d))
    assert errors == [] and any("above the front" in w for w in warnings) and any("L03 SMf: no equal-budget" in w
                                                                                    for w in warnings)
    seen = []
    load_checked(d, report=seen.append)
    assert len(seen) == 2
    with pytest.raises(InputError):
        load_checked(d, strict=True, report=lambda m: None)

    d = write_inputs(tmp_path / "eqbk")
    edit(d / "equal_budget.csv", lambda df: df.__setitem__("k", df["k"] + 1))
    assert any("equal-budget k" in e for e in check(load(d))[0])


def test_equal_budget_statistics(tmp_path):
    inp = load(write_inputs(tmp_path / "d"))
    df = deltas(inp, FAMS, report=lambda m: None)
    st = stats_table(df, FAMS)
    fit = st[st.metric == "fit"].set_index("family")
    assert (fit["n"] == 13).all() and fit["tested"].all()
    ps = {}
    for fam in FAMS:
        sub = df[df.family == fam]
        ps[fam] = signed_rank(list(sub.fit_opt), list(sub.fitness)).p_value
        assert fit.loc[fam, "p"] == pytest.approx(float(ps[fam]))
        assert fit.loc[fam, "wins"] + fit.loc[fam, "losses"] + fit.loc[fam, "ties"] == 13
    adj = holm(ps)
    assert all(fit.loc[f, "p_holm"] == pytest.approx(float(adj[f])) for f in FAMS)
    small = load(write_inputs(tmp_path / "s", n_logs=7))
    st7 = stats_table(deltas(small, FAMS, report=lambda m: None), FAMS)
    assert not st7["tested"].any() and st7["p"].isna().all()          # 2*5/2^7 > 0.05: descriptive only


def test_decomposition_components(tmp_path):
    inp = load(write_inputs(tmp_path / "d", n_logs=4, extra_opt_cols=True))
    df = components(inp, FAMS, "fitness")
    assert (df["k_star"] == 12).all() and (df["F_ref_hi"] - df["F_ref_lo"] > 0).all()
    assert (df["total_pp"] - df["selection_pp"] - df["budget_shift_pp"]).abs().max() < 1e-9
    inp.models = inp.models[~((inp.models.dataset == "L00") & (inp.models.model == "OPT_knee"))]
    df = components(inp, FAMS, "fitness")
    assert df[df.dataset == "L00"]["F_ref"].isna().all() and df[df.dataset == "L01"]["F_ref"].notna().all()


def test_budget_labels_do_not_overlap():
    road = {"k_min": 12, "k_star": 13}
    assert budget_labels(road, width=14) == [(12, "$k_{min}$", "right"), (13, "$k^*_3$", "left")]
    uti = {"k_min": 16, "k_star": 17}
    assert budget_labels(uti, width=60) == [(16, "$k_{min}$", "right"), (17, "$k^*_3$", "left")]
    far = {"k_min": 16, "k_star": 26}
    assert budget_labels(far, width=12) == [(16, "$k_{min}$", "right"), (26, "$k^*_3$", "right")]
    assert budget_labels({"k_min": 16, "k_star": float("nan")}, width=12) == [(16, "$k_{min}$", "right")]


def test_figure_lookup():
    assert figure("knee_box").__name__ == "dfgx.figures.knee_box"
    with pytest.raises(KeyError):
        figure("cd")


def add_synthetic(d: Path):
    """A synthetic example (no log): front and model sizes, no quality values, no equal-budget rows."""
    edit(d / "datasets.csv", lambda df: df.__setitem__("group", "real"))
    ds = pd.read_csv(d / "datasets.csv")
    ds.loc[len(ds)] = {"dataset": "X1", "label": "Example 1", "n_vertices": 12, "k_min": 10, "k_star": 12,
                       "k_max": 15, "W_full": 1000, "group": "synthetic"}
    ds.to_csv(d / "datasets.csv", index=False)
    front = {k: 400 + 40 * (k - 10) - (k - 10) ** 2 for k in range(10, 21)}
    pd.DataFrame(sorted(front.items()), columns=["k", "W"]).to_csv(d / "pareto" / "X1.csv", index=False)
    m = pd.read_csv(d / "models.csv")
    rows = [{"dataset": "X1", "model": f, "k": 13, "W": front[13] - 30} for f in FAMS]
    rows += [{"dataset": "X1", "model": n, "k": k, "W": front[k]}
             for n, k in (("OPT_min", 10), ("OPT_knee", 12))]
    pd.concat([m, pd.DataFrame(rows)], ignore_index=True).to_csv(d / "models.csv", index=False)


def test_synthetic_examples_are_in_the_fronts_only(tmp_path):
    d = write_inputs(tmp_path / "d", n_logs=4)
    add_synthetic(d)
    inp = load_checked(d, strict=True)                     # no "no equal-budget row" warning for X1
    assert inp.datasets["dataset"].iloc[0] == "X1"         # synthetic examples first
    q = quality(inp)
    assert "X1" not in set(q.datasets["dataset"]) | set(q.models["dataset"]) | set(q.fronts)
    assert "X1" not in set(shown(inp)["dataset"])           # the fronts figure: real logs by default
    assert shown(inp, with_examples=True)["dataset"].iloc[0] == "X1"
    notes = []
    figure("pareto_grid").make(d, tmp_path / "grid", strict=True, report=notes.append)
    _, _, st = figure("knee_box").make(d, tmp_path / "box", strict=True, report=notes.append)
    assert set(st["n"]) == {4}                            # the four real logs, not X1
    figure("equal_budget").make(d, tmp_path / "eqb", strict=True, report=notes.append)
    assert not any("X1" in n for n in notes)


def test_knee_box_differences(tmp_path):
    d = write_inputs(tmp_path / "d", n_logs=3)
    inp = load(d)
    df = differences(inp, report=lambda m: None)
    r = df[(df["dataset"] == "L00") & (df["control"] == "OPT_knee") & (df["family"] == "TWE")].iloc[0]
    m = inp.models.set_index(["dataset", "model"])
    c, h = m.loc[("L00", "OPT_knee")], m.loc[("L00", "TWE")]
    assert r["edges"] == pytest.approx(100 * (12 - 15) / 15)
    assert r["weight"] == pytest.approx(100 * (c["W"] - h["W"]) / 1000)
    assert r["fitness"] == pytest.approx(100 * (c["fitness"] - h["fitness"]))
    st = box_stats(df).set_index(["metric", "family", "control"])
    assert st.loc[("edges", "TWE", "OPT_knee"), "losses"] == 3 and st.loc[("edges", "TWE", "OPT_knee"), "n"] == 3


def test_fronts_legend_pairs_the_greedy_variants():
    from dfgx.figures.style import HEUR_FILLED, HEUR_MARKER

    assert HEUR_MARKER["TWE+G"] == HEUR_MARKER["TWE"] and HEUR_MARKER["SMf+G"] == HEUR_MARKER["SMf"]
    assert HEUR_MARKER["G"] not in {HEUR_MARKER[f] for f in ("TWE", "SMf")}
    h, heur = legend_handles()
    assert [x.get_label() for x in heur] == ["G", "TWE", "TWE+G", "SMf", "SMf+G"]
    assert [x.get_label() in HEUR_FILLED for x in heur] == [True, False, True, False, True]
    assert h[-1].get_label() == "$k_{min}$, $k^*_3$, $k^*_4$"


def test_fronts_show_the_heuristics_and_the_window():
    front = pd.DataFrame({"k": range(10, 31), "W": range(100, 121)})
    heur = pd.DataFrame({"k": [13, 15], "W": [100, 101], "model": ["G", "SMf"]})
    r = {"dataset": "T", "n_vertices": 10, "k_min": 10, "k_star": 12, "k_star4": 20}
    notes: list[str] = []
    assert k_range(r, front, heur, report=notes.append) == (10, 21)                       # one past the second knee
    assert k_range({**r, "k_star4": 14}, front, heur, report=notes.append) == (10, 17)    # two past the densest heuristic
    assert k_range({**r, "n_vertices": 14, "k_star4": 14}, front, heur, report=notes.append) == (10, 21)  # floor(1.5|V|)
    assert k_range({"dataset": "S", "n_vertices": 8, "k_min": 10}, front, heur.iloc[0:0], report=notes.append) == (10, 15)  # k_min + 5
    assert k_range({**r, "k_star4": float("nan")}, front.head(5), heur, report=notes.append) == (10, 14)  # within the computed front
    assert any("T: front ends at 14, before 17" in m for m in notes)
    assert k_range({**r, "k_star": 25, "k_star4": 14}, front, heur, report=notes.append) == (10, 26)      # the knee is shown
    big_front = pd.DataFrame({"k": range(100, 301), "W": range(100, 301)})
    big_heur = pd.DataFrame({"k": [200], "W": [150], "model": ["SMf"]})
    assert k_range({"dataset": "B", "n_vertices": 100, "k_min": 100, "k_star": 120, "k_star4": 140},
                   big_front, big_heur, report=notes.append) == (100, 205)                # 5% past the densest heuristic


def test_markers_that_would_overlap_are_spread():
    from dfgx.figures.pareto_grid import spread_markers
    # BPIC 2011: G, TWE+G and SMf+G 4-6 edges apart on a range of 360 edges; TWE far away
    xs = spread_markers([("SMf+G", 928, 25), ("G", 918, 25), ("TWE+G", 924, 24), ("TWE", 1121, 69)], 360, 80)
    assert xs["TWE"] == 1121 and xs["G"] < xs["TWE+G"] < xs["SMf+G"]
    assert min(xs["TWE+G"] - xs["G"], xs["SMf+G"] - xs["TWE+G"]) == pytest.approx(0.035 * 360)
    assert xs["TWE+G"] == pytest.approx((918 + 924 + 928) / 3)
    # identical models in the order of FAMILIES, and none on the knee (UTI Cases)
    same = [(f, 17, 90) for f in ("SMf", "TWE", "SMf+G", "TWE+G", "G")]
    xs = spread_markers(same, 7, 50, fixed=[(17, 90)])
    assert [f for f, _ in sorted(xs.items(), key=lambda kv: kv[1])] == ["G", "TWE+G", "SMf+G", "TWE", "SMf"]
    assert all(abs(x - 17) >= 0.9 * 0.035 * 7 for x in xs.values())
    # far apart vertically: no spreading
    assert spread_markers([("G", 10, 20), ("TWE", 10, 80)], 10, 100) == {"G": 10, "TWE": 10}


def test_short_labels_and_text_font():
    import matplotlib as mpl

    from dfgx.figures.style import FONT_DIR, FONT_FAMILY, apply_style, row_label, short_label
    assert short_label("BPIC 2011 (Hospital Log)") == "BPIC 2011" and short_label("UTI Cases") == "UTI Cases"
    assert row_label({"label": "BPIC 2015 (Mun. 1)", "n_vertices": 400}) == "BPIC 2015 (400)"
    assert sorted(p.name for p in FONT_DIR.glob("*.ttf")) == ["dfgxroman-bold.ttf", "dfgxroman-regular.ttf"]
    apply_style()
    from matplotlib import font_manager
    assert mpl.rcParams["font.serif"][0] == FONT_FAMILY
    assert Path(font_manager.findfont(font_manager.FontProperties(family="serif"))).parent == FONT_DIR
    bold = font_manager.findfont(font_manager.FontProperties(family="serif", weight="bold"))
    assert Path(bold).name == "dfgxroman-bold.ttf"


def test_equal_budget_upper_end_of_the_axis():
    from dfgx.figures.equal_budget import _upper
    assert _upper([51.0, 49.2, 63.8], 45) == 70 and _upper([10.0, float("nan")], 45) == 45 and _upper([], 45) == 45


def test_equal_budget_without_rows(tmp_path):
    """No equal-budget rows (e.g. no event logs): an empty figure, not an error."""
    import pandas as pd

    from dfgx.figures.equal_budget import plot
    ds = pd.DataFrame(columns=["dataset", "label", "n_vertices"])
    df = pd.DataFrame(columns=["dataset", "family", "d_fit", "d_fit_lo", "d_fit_hi", "d_pent", "d_pent_lo",
                               "d_pent_hi", "pent_opt"])
    pdf, png = plot(ds, df, ["G", "TWE"], (-15.0, 45.0), tmp_path / "eqb")
    assert pdf.exists() and png.exists()


def test_equal_budget_split_produces_aligned_subfigures(tmp_path):
    """Split writes <out>_a and <out>_b with identical width even when one block has much longer labels."""
    import matplotlib.image as mpimg

    d = write_inputs(tmp_path / "d", n_logs=4)
    edit(d / "datasets.csv", lambda df: df.__setitem__("label", df["label"].where(df.dataset != "L00", "A Very Long Process Name")))
    edit(d / "equal_budget.csv", lambda df: df.__setitem__("pent_opt", df["pent_opt"].where(~df.dataset.isin(["L02", "L03"]), float("nan"))))
    files, _, _ = figure("equal_budget").make(d, tmp_path / "eqb", report=lambda m: None)
    names = [p.name for p in files]
    assert names == ["eqb_a.pdf", "eqb_a.png", "eqb_b.pdf", "eqb_b.png"]
    assert all(p.exists() for p in files) and not (tmp_path / "eqb.pdf").exists()
    img_a, img_b = mpimg.imread(tmp_path / "eqb_a.png"), mpimg.imread(tmp_path / "eqb_b.png")
    assert img_a.shape[1] == img_b.shape[1]
