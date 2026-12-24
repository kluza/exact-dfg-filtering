"""The pipeline in quick mode from zero.

Quick mode: the illustrative example of the article, the two examples of [1] and two small logs
(UTI, Road Traffic). Checks: every stage runs and the verify gates pass; the values of the
illustrative example equal those of ``tests/data/illustrative_example``; the quality values on the two logs equal those of the article (the mean fitness of the
traces, the measure of the article, and the fitness of the whole log, the alternative measure),
without self-loops as in [1], and with the self-loops of the full DFG restored before the
evaluation (the robustness check of the article); the tables compile; a second run skips every stage; a
changed parameter makes the stages that read it and every stage after them stale; a damaged
output or a changed input file of [1] is detected. Entropia runs when it is installed
(``DFGX_ENTROPIA_DIR``); otherwise verify notes it and the precision checks are skipped.

Without the two logs (``data/event_logs`` or ``DFGX_EVENT_LOGS``) the tests of their quality
values are skipped; the run without them (only the log of the illustrative example, which is in
the repository) is tested in every case.
"""
import csv
import json
import shutil
from pathlib import Path

import pytest

from conftest import LOGS_DIR
from dfgx.pipeline import ORDER, StageError, load, run, stage_status
from dfgx.pipeline.__main__ import main

REPO = Path(__file__).resolve().parents[2]
UTI, ROAD = "Logboek-3-casus-UWI", "Road-Traffic-Fine-Management-Process"
EXAMPLE = "illustrative-example"
HAVE_LOGS = all((LOGS_DIR / f).exists() for f in ("UTI_Cases.xes", "Road_Traffic.xes"))
needs_logs = pytest.mark.skipif(not HAVE_LOGS, reason=f"UTI_Cases.xes and Road_Traffic.xes not in {LOGS_DIR}")


def rows(path):
    return list(csv.DictReader(open(path, newline="")))


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    results = tmp_path_factory.mktemp("quick")
    status = run(load(REPO, "quick"), results=results, report=lambda m: None)
    return results, status


def test_runs_without_the_downloaded_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("DFGX_ENTROPIA_DIR", str(tmp_path / "no-entropia"))
    monkeypatch.setenv("DFGX_EVENT_LOGS", str(tmp_path / "no-logs"))
    results = tmp_path / "results"
    messages = []
    status = run(load(REPO, "quick"), results=results, report=messages.append)
    assert status == {name: "ran" for name in ORDER}
    v = json.loads((results / "s15_verify" / "verify.json").read_text())
    assert v["passed"] and any("logs missing" in n for n in v["notes"])
    assert any("UTI_Cases.xes missing" in m for m in messages)
    assert any("figures of fitness and precision are left out" in m for m in messages)
    assert {p.name for p in (results / "s14_tables_figures" / "figures").glob("*.pdf")} == {"fig_pareto_grid.pdf"}
    assert {r["dataset"] for r in rows(results / "s08_fitness" / "fitness.csv")} == {EXAMPLE}


@needs_logs
def test_runs_from_zero_and_passes_the_gates(quick):
    results, status = quick
    assert status == {name: "ran" for name in ORDER}
    v = json.loads((results / "s15_verify" / "verify.json").read_text())
    assert v["passed"] and v["mode"] == "quick"
    for name in ORDER:
        m = json.loads((results / name / "manifest.json").read_text())
        assert m["status"] == "ok" and m["versions"]["highs"] and m["outputs"]


def precision_available(results) -> bool:
    return json.loads((results / "s09_entropia" / "setup.json").read_text())["available"]


def slot_value(results, dataset, slot, metric="fitness", alt=False):
    from dfgx.report import loads
    values = loads((results / "s11_analysis" / ("values_alt.json" if alt else "values.json")).read_text())
    return values[dataset][slot][metric]["value"]


def fitness_of(results, dataset, slot, measure):
    from dfgx.pipeline.stages.s11_analysis import fitness_value
    from dfgx.report import loads
    h = loads((results / "s11_analysis" / "values.json").read_text())[dataset][slot]["model_hash"]
    r = next(r for r in rows(results / "s08_fitness" / "fitness.csv") if (r["dataset"], r["model_hash"]) == (dataset, h))
    return fitness_value(r, measure)


def test_illustrative_example(quick):
    """The pipeline gives the values of the illustrative example of the article."""
    results, _ = quick
    ex = json.loads((REPO / "tests/data/illustrative_example/illustrative_example.json").read_text())
    km = {r["dataset"]: r for r in rows(results / "s04_kmin" / "kmin.csv")}[EXAMPLE]
    model = {(r["dataset"], r["model"]): int(r["k"]) for r in rows(results / "s06_knee" / "knee.csv")}
    knees = {r["window"]: r for r in rows(results / "s05_frontier" / "knees.csv") if r["dataset"] == EXAMPLE}
    knee, knee4 = knees["main"], knees["wide"]
    assert (int(km["k"]), model[EXAMPLE, "OKnee3"], int(knee["k_star"]), int(knee["k_max"])) == \
        tuple(ex["budgets"][k] for k in ("k_min", "knee", "knee", "k_max"))
    assert (model[EXAMPLE, "OKnee4"], int(knee4["k_star"]), int(knee4["k_max"])) == \
        tuple(ex["budgets"][k] for k in ("knee4", "knee4", "k_max4"))
    assert all(r["k_bisection"] == r["k_star"] for r in knees.values() if r["window"] in ("main", "wide"))
    front = {r["k"]: int(r["W"]) for r in rows(results / "s05_frontier" / "pareto" / f"{EXAMPLE}.csv")}
    assert front == ex["frontier_full"]
    heur = {r["family"]: r for r in rows(results / "s03_heuristics" / "heuristics.csv") if r["dataset"] == EXAMPLE}
    assert {f: (int(r["k"]), int(r["W"])) for f, r in heur.items()} == {f: (x["k"], x["W"])
                                                                       for f, x in ex["heuristics"].items()}
    optima = {x["k"]: x for x in ex["optima"].values()}
    with_entropia = precision_available(results)
    from dfgx.report import loads
    values = loads((results / "s11_analysis" / "values.json").read_text())[EXAMPLE]
    for slot, v in values.items():
        want = ex["heuristics"][slot] if slot in heur else optima[v["k"]]
        assert v["W"] == want["W"] and round(float(v["fitness"]["value"]), 9) == round(want["fitness"], 9), slot
        if with_entropia:
            assert round(v["p_ent"]["value"], 9) == round(want["precision"], 9), slot
    assert {s for s in values if s.startswith("k")} == {"k12", "k14", "k15"}
    an = json.loads((results / "s11_analysis" / "analysis.json").read_text())
    assert EXAMPLE not in {r["dataset"] for r in an["equal_budget"]["rows"]}        # not in the statistics
    minimum = (results / "s14_tables_figures" / "table_optima_comparison.tex").read_text()
    # the tables of the article show the real-life logs only (the example is described in its own figure)
    assert "Illustrative example" not in minimum and "UTI Cases" in minimum


@needs_logs
def test_quality_values_equal_the_article(quick):
    results, _ = quick
    # without self-loops (the article and [1]; Road Traffic has one activity with a self-loop, UTI none)
    article = {(UTI, "G"): 0.8813, (UTI, "OM"): 0.6222, (UTI, "OKnee3"): 0.8813,
               (ROAD, "G"): 0.6532, (ROAD, "TWE"): 0.8938, (ROAD, "OM"): 0.4927, (ROAD, "OKnee3"): 0.8805,
               (ROAD, "k17"): 0.9684}                                     # fitness of the whole log
    assert {key: round(float(fitness_of(results, *key, "log")), 4) for key in article} == article
    trace = {(UTI, "G"): 0.9060, (UTI, "OM"): 0.6381, (UTI, "OKnee3"): 0.9060,
             (ROAD, "G"): 0.6117, (ROAD, "TWE"): 0.8865, (ROAD, "OM"): 0.4762, (ROAD, "OKnee3"): 0.8774,
             (ROAD, "k17"): 0.9765}                                    # mean over traces (main measure)
    assert {key: round(float(slot_value(results, *key)), 4) for key in trace} == trace
    # with the self-loops of the full DFG restored (the robustness check of the article)
    restored = {(UTI, "G"): 0.9060, (UTI, "OM"): 0.6381, (ROAD, "G"): 0.6119, (ROAD, "TWE"): 0.8868,
                (ROAD, "OM"): 0.4779, (ROAD, "OKnee3"): 0.8777, (ROAD, "k17"): 0.9800}
    assert {key: round(float(slot_value(results, *key, alt=True)), 4) for key in restored} == restored
    an = json.loads((results / "s11_analysis" / "analysis.json").read_text())
    assert an["fitness_measure"] == "trace" and an["alternative_fitness"]["measure"] == "log"
    assert an["self_loops"] == "none" and an["alternative_self_loops"]["self_loops"] == "restore"
    if not precision_available(results):
        pytest.skip("Entropia not installed (set DFGX_ENTROPIA_DIR)")
    article = {(UTI, "OM"): 0.9578, (UTI, "G"): 1.0, (ROAD, "G"): 0.9612, (ROAD, "TWE"): 0.9688,
               (ROAD, "OM"): 0.7154, (ROAD, "OKnee3"): 0.9926, (ROAD, "k17"): 0.9048}
    assert {key: round(slot_value(results, *key, "p_ent"), 4) for key in article} == article
    restored = {(UTI, "OM"): 0.9578, (UTI, "G"): 1.0, (ROAD, "G"): 0.9562, (ROAD, "TWE"): 0.9667,
                (ROAD, "OM"): 0.7215, (ROAD, "OKnee3"): 0.9885, (ROAD, "k17"): 0.9035}
    assert {key: round(slot_value(results, *key, "p_ent", alt=True), 4) for key in restored} == restored
    dom = an["dominance"]
    assert (dom["fitness"]["either"]["n"], dom["fitness"]["either"]["dominated"]) == (10, 3)


@needs_logs
def test_tables_figures_and_times(quick, tmp_path, compile_tables):
    results, _ = quick
    paper = results / "s14_tables_figures"
    from dfgx.pipeline.stages.s14_tables_figures import GENERATORS
    runtime = (paper / "table_runtime.tex").read_text()
    assert "UTI Cases" in runtime and "Road Traffic Fines" in runtime and "Example" not in runtime
    fig = results / "s12_fig_inputs"
    eqb = {(r["dataset"], r["family"]): r for r in rows(fig / "equal_budget.csv")}
    models = {(r["dataset"], r["model"]): r for r in rows(fig / "models.csv")}
    assert (round(float(eqb[ROAD, "TWE"]["fit_opt"]), 4), round(float(models[ROAD, "TWE"]["fitness"]), 4)) == \
        (0.9765, 0.8865)
    runs = rows(results / "s13_runtime" / "runs.csv")
    exact = [r for r in runs if r["problem"] in ("lex", "minsize", "kmin", "knee")]
    assert {r["problem"] for r in runs} == {"lex", "minsize", "kmin", "knee", "G", "TWE", "TWE+G", "SMf+G"}
    assert {r["problem"] for r in exact} == {"lex", "minsize", "kmin", "knee"} and {r["cuts"] for r in exact} == {"True", "False"}
    assert {p.name for p in (paper / "figures").glob("*.pdf")} == {"fig_equal_budget.pdf", "fig_decomposition.pdf",
                                                                  "fig_knee_box.pdf", "fig_pareto_grid.pdf"}
    assert "LP gap" in runtime and r"\sum_e x_e" in runtime
    fig_ds = rows(results / "s12_fig_inputs" / "datasets.csv")      # the fronts show the synthetic examples too
    assert [(r["group"], r["k_star"] != "") for r in fig_ds][:2] == [("synthetic", True), ("synthetic", True)]
    assert {r["dataset"] for r in rows(results / "s12_fig_inputs" / "equal_budget.csv")} == {UTI, ROAD}
    numbers = json.loads((paper / "numbers.json").read_text())["macros"]
    compile_tables(paper, [g.FILE for g in GENERATORS if g.FILE != "numbers"], tmp_path, numbers)


def test_values(quick):
    results, _ = quick
    kmin = {r["dataset"]: r for r in rows(results / "s04_kmin" / "kmin.csv")}
    assert (kmin[UTI]["k"], kmin[UTI]["w_star"], kmin[ROAD]["k"], kmin[ROAD]["w_star"]) == ("16", "4451", "12", "531861")
    knees = {(r["dataset"], r["window"]): r["k_star"] for r in rows(results / "s05_frontier" / "knees.csv")}
    assert (knees[UTI, "main"], knees[ROAD, "main"]) == ("17", "14")
    knee = {(r["dataset"], r["model"]): int(r["k"]) for r in rows(results / "s06_knee" / "knee.csv")}
    assert (knee[UTI, "OKnee3"], knee[ROAD, "OKnee3"], knee[UTI, "OKnee4"], knee[ROAD, "OKnee4"]) == (17, 14, 17, 16)
    assert (knees[UTI, "wide"], knees[ROAD, "wide"]) == ("17", "16")
    kmin_lp = {r["dataset"]: r for r in rows(results / "s04_kmin" / "kmin.csv")}
    assert float(kmin_lp[UTI]["lp_bound_nocuts"]) < float(kmin_lp[UTI]["lp_bound_cuts"]) <= 16 + 1e-9
    heur = rows(results / "s03_heuristics" / "heuristics.csv")
    assert all(r["ref1_identical"] == "True" for r in heur if r["dataset"] in (UTI, ROAD))
    eqb = rows(results / "s07_equal_budget" / "equal_budget.csv")
    assert all(int(r["w_star"]) >= int(r["w_heur"]) for r in eqb) and len(eqb) == 25
    assert (results / "s14_tables_figures" / "table_pareto_summary.tex").exists()
    assert (results / "cache" / "fronts" / f"{UTI}.jsonl").exists()


def test_second_run_skips_everything(quick):
    results, _ = quick
    assert set(run(load(REPO, "quick"), results=results, report=lambda m: None).values()) == {"current"}
    assert set(stage_status(load(REPO, "quick"), results).values()) == {"current"}


def copy_config(tmp_path) -> Path:
    cfg = tmp_path / "config"
    shutil.copytree(REPO / "config", cfg)
    return cfg


def test_changed_parameter_and_damaged_output(quick, tmp_path):
    results, _ = quick
    work = tmp_path / "results"
    shutil.copytree(results, work)
    cfg = copy_config(tmp_path)
    text = (cfg / "experiment.toml").read_text().replace("max_optima = 10", "max_optima = 9")
    (cfg / "experiment.toml").write_text(text)
    st = stage_status(load(REPO, "quick", config_dir=str(cfg)), work)
    stale = {n for n, s in st.items() if s != "current"}
    assert {"s04_kmin", "s06_knee", "s07_equal_budget"} <= stale
    assert {"s01_data", "s02_facts", "s03_heuristics"}.isdisjoint(stale)
    assert set(ORDER[ORDER.index("s04_kmin"):]) <= stale         # every stage after s04 depends on it
    st = stage_status(load(REPO, "quick", overrides={"analysis.n_boot": 500}), work)
    assert st["s11_analysis"] == "stale" and st["s08_fitness"] == "current"
    st = stage_status(load(REPO, "quick", overrides={"execution.fitness_workers": 7}), work)
    assert set(st.values()) == {"current"}                       # how fast, not what
    # a damaged output makes its stage stale; running again restores it
    kmin_csv = work / "s04_kmin" / "kmin.csv"
    kmin_csv.write_text(kmin_csv.read_text().replace("4451", "4450"))
    assert stage_status(load(REPO, "quick"), work)["s04_kmin"] == "stale"
    status = run(load(REPO, "quick"), results=work, report=lambda m: None)
    assert status["s04_kmin"] == "ran" and "4451" in kmin_csv.read_text()


def test_changed_input_file_of_ref1_is_refused(tmp_path):
    cfg = copy_config(tmp_path)
    sums = (cfg / "checksums.sha256").read_text().splitlines()
    sums = [("0" * 64 + line[64:]) if line.endswith("Logboek-3-casus-UWI-full.tgf") else line for line in sums]
    (cfg / "checksums.sha256").write_text("\n".join(sums) + "\n")
    with pytest.raises(StageError, match="differs from the pinned"):
        run(load(REPO, "quick", config_dir=str(cfg)), ["s01_data"], results=tmp_path / "r", report=lambda m: None)
    m = json.loads((tmp_path / "r" / "s01_data" / "manifest.json").read_text())
    assert m["status"] == "failed" and "Logboek" in m["error"]


def test_command_line(quick, capsys, tmp_path):
    results, _ = quick
    assert main(["status", "--mode", "quick", "--results", str(results), "--root", str(REPO)]) == 0
    assert "s05_frontier" in capsys.readouterr().out
    assert main(["run", "--mode", "quick", "--stages", "s02_facts", "--results", str(results), "--root", str(REPO)]) == 0
    work = tmp_path / "results"
    shutil.copytree(results, work)
    assert main(["run", "--mode", "quick", "--stages", "s09_entropia", "--set", "entropia.enabled=false",
                 "--results", str(work), "--root", str(REPO)]) == 0
    setup = json.loads((work / "s09_entropia" / "setup.json").read_text())
    assert setup["enabled"] is False and not setup["available"]
    assert json.loads((work / "s09_entropia" / "manifest.json").read_text())["overrides"] == {"entropia.enabled": False}
    assert main(["run", "--set", "nonsense", "--results", str(work), "--root", str(REPO)]) == 2
    assert main(["run", "--mode", "quick", "--set", "runtime.enabled=false", "--results", str(work),
                 "--root", str(REPO)]) == 0
    v = json.loads((work / "s15_verify" / "verify.json").read_text())
    assert v["passed"] and any("not measured" in n for n in v["notes"])
    assert not any("Entropia disabled" in n for n in v["notes"])          # the override was for one run only
    t = (work / "s14_tables_figures" / "table_runtime.tex").read_text()     # no times; the LP gaps of s04 remain
    assert r"UTI Cases & --- & --- & --- & --- & --- & --- & 80\%" in t


@needs_logs
def test_logs_command_and_a_log_that_fails_its_gate(quick, tmp_path, capsys):
    results, _ = quick
    assert main(["logs", "--mode", "quick", "--results", str(results), "--root", str(REPO)]) == 0
    assert "3 of 3 logs ok" in capsys.readouterr().out
    # a log that does not induce its DFG is skipped by s08_fitness; the other logs are computed, verify fails
    work = tmp_path / "results"
    shutil.copytree(results, work)
    cfg = copy_config(tmp_path)
    text = (cfg / "datasets.toml").read_text().replace('log = "UTI_Cases.xes"', 'log = "Road_Traffic.xes"')
    (cfg / "datasets.toml").write_text(text)
    c = load(REPO, "quick", config_dir=str(cfg))
    with pytest.raises(StageError, match="gates failed"):
        run(c, results=work, report=lambda m: None)
    logs = {r["dataset"]: r for r in rows(work / "s08_fitness" / "logs.csv")}
    assert logs[UTI]["matches_dfg"] == "False" and "does not induce" in logs[UTI]["error"]
    assert logs[ROAD]["matches_dfg"] == "True"
    assert {r["dataset"] for r in rows(work / "s08_fitness" / "slots.csv")} == {ROAD, EXAMPLE}
    v = json.loads((work / "s15_verify" / "verify.json").read_text())
    assert v["gates"]["2 logs induce the full DFGs"] and not v["passed"]


def test_nesting_of_the_illustrative_example(quick):
    """s10_nesting against the optima stored with the illustrative example (unique at every budget)."""
    results, _ = quick
    ex = json.loads((REPO / "tests/data/illustrative_example/illustrative_example.json").read_text())
    sets = {x["k"]: {tuple(e) for e in x["edges"]} for x in ex["optima"].values()}
    got = {int(r["k"]): r for r in rows(results / "s10_nesting" / "nesting.csv") if r["dataset"] == EXAMPLE}
    assert sorted(got) == sorted(sets) == list(range(ex["budgets"]["k_min"], ex["budgets"]["k_max"] + 1))
    for k in sorted(sets)[:-1]:
        assert got[k]["nested_in_next"] == str(sets[k] <= sets[k + 1]), k
        assert (int(got[k]["removed_next"]), int(got[k]["added_next"])) == (len(sets[k] - sets[k + 1]),
                                                                            len(sets[k + 1] - sets[k])), k
    assert {k: int(r["W"]) for k, r in got.items()} == {k: ex["frontier_full"][str(k)] for k in sets}
    s = {r["dataset"]: r for r in rows(results / "s10_nesting" / "summary.csv")}[EXAMPLE]
    nested = sum(sets[k] <= sets[k + 1] for k in sorted(sets)[:-1])
    assert (int(s["pairs"]), int(s["nested"]), int(s["not_nested"])) == (len(sets) - 1, nested, len(sets) - 1 - nested)
    assert int(s["not_nested"]) > 0                     # the optima of the example are not nested


def gates(work):
    """Run the gates on (changed) results as they are, without running the stages before them."""
    from dfgx.pipeline import Context
    from dfgx.pipeline.stages import s15_verify
    out = work / "gates"
    out.mkdir(exist_ok=True)
    try:
        s15_verify.run(Context(load(REPO, "quick"), work, report=lambda m: None), out)
    except ValueError as e:
        assert "gates failed" in str(e)
    return {g.split()[0]: p for g, p in json.loads((out / "verify.json").read_text())["gates"].items()}


def test_gates_find_a_wrong_model(quick, tmp_path):
    results, _ = quick
    assert not any(gates(results).values())
    work = tmp_path / "results"
    shutil.copytree(results, work)
    # a reported model that is an optimum, but not the canonical one (example-02 has 5 optima at k_min)
    s04 = work / "s04_kmin"
    reported = s04 / "models" / "example-02" / "OM.tgf"
    other = next(p for p in sorted((s04 / "optima" / "example-02" / "kmin").glob("*.tgf"))
                 if p.read_text() != reported.read_text())
    original = reported.read_text()
    reported.write_text(other.read_text())
    failed = gates(work)
    assert any("not the canonical one" in p for p in failed["4"])
    reported.write_text(original)
    # a model with an edge too many for its budget
    knee = work / "s06_knee" / "models" / EXAMPLE / "OKnee3.tgf"
    original = knee.read_text()
    knee.write_text((work / "s06_knee" / "models" / EXAMPLE / "OKnee4.tgf").read_text())
    failed = gates(work)
    assert any("edges, budget 13" in p for p in failed["4"])
    knee.write_text(original)
    # a window with a knee whose model is missing from s06, and a knee model at another budget
    table = work / "s06_knee" / "knee.csv"
    lines = table.read_text().splitlines()
    table.write_text("\n".join(x for x in lines if not x.startswith(f"{EXAMPLE},OKnee4,")) + "\n")
    failed = gates(work)
    assert failed["10"] == [f"{EXAMPLE}: knee 14 in its window, but no model OKnee4"]
    table.write_text("\n".join(x.replace(f"{EXAMPLE},OKnee3,main,13,", f"{EXAMPLE},OKnee3,main,12,") for x in lines) + "\n")
    assert any(p.startswith(f"{EXAMPLE}: OKnee3 at k = 12") for p in gates(work)["10"])
    table.write_text("\n".join(lines) + "\n")
    # a front that does not start at the minimum of s04
    kmin = work / "s04_kmin" / "kmin.csv"
    kmin.write_text(kmin.read_text().replace(f"{EXAMPLE},11,160,", f"{EXAMPLE},11,161,"))
    assert gates(work)["5"]


def test_gate_finds_precision_from_another_setup(quick, tmp_path):
    results, _ = quick
    if not precision_available(results):
        pytest.skip("Entropia not installed (set DFGX_ENTROPIA_DIR)")
    for column in ("translation", "entropia_jar_sha256"):
        work = tmp_path / column
        shutil.copytree(results, work)
        table = work / "s09_entropia" / "precision.csv"
        data = rows(table)
        assert any(r["status"] == "ok" for r in data)
        with open(table, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(data[0]))
            w.writeheader()
            w.writerows(dict(r, **{column: r[column] + "x"}) for r in data)
        assert any("another setup" in p for p in gates(work)["6"]), column
