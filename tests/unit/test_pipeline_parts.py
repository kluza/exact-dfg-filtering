"""Parts of the pipeline: command-line overrides, the input hash cache, timing runs."""
import os
from pathlib import Path

import pytest

from dfgx.exact import ExactModel, SolverError
from dfgx.io.tgf import file_sha256, read_tgf
from dfgx.pipeline import ConfigError, load
from dfgx.pipeline.config import parse_overrides, parse_value
from dfgx.pipeline.run import BIG, Context
from dfgx.pipeline.stages.s13_runtime import measure, speedups, summarise

REPO = Path(__file__).resolve().parents[2]


def test_overrides():
    assert parse_value("10") == 10 and parse_value("1e-4") == 1e-4 and parse_value("false") is False
    assert parse_value('["a", "b"]') == ["a", "b"] and parse_value('"1.17"') == "1.17" and parse_value("all") == "all"
    o = parse_overrides(["entropia.enabled=false", "runtime.reps = 3", "nesting.exclude=[\"BPIC-2011\"]"])
    assert o == {"entropia.enabled": False, "runtime.reps": 3, "nesting.exclude": ["BPIC-2011"]}
    cfg = load(REPO, "quick", overrides=o)
    assert cfg.section("entropia")["enabled"] is False and cfg.section("runtime")["reps"] == 3
    assert cfg.section("runtime")["warmup"] == 1 and cfg.overrides == o
    assert cfg.section("nesting")["exclude"] == ["BPIC-2011"]
    assert load(REPO, "quick").section("runtime")["reps"] == 2          # mode override, no command line
    with pytest.raises(ConfigError):
        parse_overrides(["reps=3"])
    with pytest.raises(ConfigError):
        load(REPO, "quick", overrides={"solver.threads.x": 1})
    a = load(REPO, "quick")
    assert a.section("evaluation")["self_loops"] == "none"
    with pytest.raises(ConfigError):
        load(REPO, "quick", overrides={"evaluation.self_loops": "some"})


def test_code_hash_ignores_comments_and_docstrings(tmp_path):
    from dfgx.provenance import code_text
    a, b, c = (tmp_path / f"{n}.py" for n in "abc")
    a.write_text('def f(x):\n    """Doc."""\n    # note\n    return x + 1\n')
    b.write_text('def f(x):\n    """Another doc."""\n    return x + 1  # other note\n')
    c.write_text('def f(x):\n    return x + 2\n')
    assert code_text(a) == code_text(b) != code_text(c)


def test_event_logs_folder(tmp_path, monkeypatch):
    from dfgx.pipeline.run import input_label
    monkeypatch.delenv("DFGX_EVENT_LOGS", raising=False)
    cfg = load(REPO, "quick")
    uti = next(d for d in cfg.datasets if d.log == "UTI_Cases.xes")
    assert cfg.log_path(uti) == REPO / "data" / "event_logs" / "UTI_Cases.xes"
    monkeypatch.setenv("DFGX_EVENT_LOGS", str(tmp_path))
    cfg = load(REPO, "quick")
    assert cfg.log_path(uti) == tmp_path.resolve() / "UTI_Cases.xes"
    ctx = Context(cfg, tmp_path / "results", lambda m: None)
    assert input_label(ctx, cfg.log_path(uti)) == "event_logs/UTI_Cases.xes"          # the same key anywhere
    assert input_label(ctx, REPO / "config" / "datasets.toml") == "config/datasets.toml"


def test_input_hash_cache(tmp_path):
    ctx = Context(load(REPO, "quick"), tmp_path / "results", lambda m: None)
    small = tmp_path / "small.txt"
    small.write_text("x")
    big = tmp_path / "big.bin"
    big.write_bytes(os.urandom(1024) * (BIG // 1024 + 1))
    assert ctx.file_sha(small) == file_sha256(small) and ctx.file_sha(tmp_path / "none") is None
    sha = ctx.file_sha(big)
    assert sha == file_sha256(big) and (tmp_path / "results" / "cache" / "sha256.json").exists()
    st = big.stat()
    with open(big, "r+b") as fh:            # same size and time: the remembered hash is used
        fh.write(b"\0")
    os.utime(big, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert Context(ctx.cfg, ctx.results, lambda m: None).file_sha(big) == sha
    os.utime(big, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))   # newer: hashed again
    assert Context(ctx.cfg, ctx.results, lambda m: None).file_sha(big) == file_sha256(big) != sha


def test_timing_runs_and_censoring():
    dfg = read_tgf(REPO / "data/dfgs/real-life/Logboek-3-casus-UWI-full.tgf")[0].without_self_loops()
    model = ExactModel(dfg)
    runs = measure(model, "lex", 16, 0.0, 4451, reps=3, warmup=1, time_limit=None)
    assert [r["phase"] for r in runs] == ["warmup", "timed", "timed", "timed"]
    assert all(r["certified"] and r["W"] == 4451 and r["k_found"] == 16 for r in runs)
    s = summarise(runs)
    assert s["n"] == 3 and not s["censored"] and s["min"] <= s["median"] <= s["max"]
    with pytest.raises(SolverError):
        measure(model, "fixed", 17, 0.0, 4452, reps=1, warmup=0, time_limit=None)     # not W*(17)
    big = ExactModel(read_tgf(REPO / "data/dfgs/real-life/BPIC-2011-full.tgf")[0].without_self_loops(), tighten=False)
    runs = measure(big, "lex", 824, 0.0, 27334, reps=5, warmup=1, time_limit=0.5)
    assert len(runs) == 1 and runs[0]["status"] == "time_limit" and runs[0]["time_run"] == 0.5
    s = summarise(runs)
    assert s["censored"] and s["n"] == 1 and s["mean"] == 0.5
    runs = measure(model, "lex", 16, 0.0, 4451, reps=10, warmup=0, time_limit=None, budget=1e-9)
    assert len(runs) == 3                    # the time budget stops after the minimum of three timed runs


def test_speedups():
    def row(ds, p, cuts, med, cens=False, k=10):
        return {"dataset": ds, "problem": p, "k": k, "cuts": cuts, "gap": 0.0, "median": med, "censored": cens}
    summary = [row(d, p, c, (1.0 if c else f) * (1 + i), cens=(d == "B" and not c and p == "lex"))
               for i, d in enumerate("ABC") for f in (2.0,) for p in ("lex", "kmin") for c in (True, False)]
    s = speedups(summary, {"A", "B", "C"}, ("lex", "kmin"))
    assert s["n"] == 3 and s["median_speedup"] == 2.0 and s["faster"] == 3 and s["censored"] == 1
    assert s["per_dataset"]["B"] == {"with_cuts": 4.0, "without_cuts": 8.0, "speedup": 2.0, "censored": True}
    assert s["p_two_sided"] == "1/4" and s["p_greater"] == "1/8"
    # k* = k_min: one problem, counted once in the sums
    two = [row("A", "lex", True, 1.0), row("A", "lex", False, 2.0), row("A", "kmin", True, 1.0),
           row("A", "kmin", False, 9.0), row("A", "knee", True, 1.0), row("A", "knee", False, 9.0)]
    s = speedups(two, {"A"}, ("lex", "kmin", "knee"))
    assert s["per_dataset"]["A"]["with_cuts"] == 2.0 and s["per_dataset"]["A"]["without_cuts"] == 11.0
    # a log without a knee: the problems it has
    s = speedups(two[:4], {"A"}, ("lex", "kmin", "knee"))
    assert s["per_dataset"]["A"]["with_cuts"] == 2.0


def test_two_stage_first_stage_and_lp_bounds():
    """The first stage of the two-stage alternative finds k_min; the LP bounds are below it, and the
    degree cuts make the bound at least |V| - 1."""
    from dfgx.diagnostics import lp_bound, min_size
    dfg = read_tgf(REPO / "data/dfgs/real-life/Sepsis-Cases-Event-Log-full.tgf")[0].without_self_loops()
    for cuts in (True, False):
        model = ExactModel(dfg, tighten=cuts)
        r = min_size(model, reference_k=18)
        assert r.k == 18 and r.certified and r.w_loss is None
        b = lp_bound(model)
        assert b["lp_bound"] <= 18 + 1e-9 and b["cuts"] is cuts
        assert (b["lp_bound"] >= model.n - 1 - 1e-6) is cuts                # weak without the cuts
    runs = measure(ExactModel(dfg), "minsize", 18, 0.0, None, reps=2, warmup=0, time_limit=None)
    assert [r["k_found"] for r in runs] == [18, 18] and all(r["w_loss"] is None for r in runs)
    with pytest.raises(SolverError):
        min_size(ExactModel(dfg), reference_k=17)


def test_self_loops_restored_before_evaluation():
    from dfgx.pipeline.stages.slots import evaluated_model
    full = read_tgf(REPO / "data/dfgs/real-life/Sepsis-Cases-Event-Log-full.tgf")[0]
    loops = full.self_loops()
    assert len(loops) == 5
    model = ExactModel(full.without_self_loops()).fixed_k(20).as_dfg()
    restored = evaluated_model(model, full, "restore")
    assert restored.edge_count == model.edge_count + len(loops)
    assert set(restored.edges) - set(model.edges) == set(loops)
    assert evaluated_model(model, full, "none") is model
    assert evaluated_model(restored, full, "restore").edge_count == restored.edge_count     # not twice
    with pytest.raises(ValueError):
        evaluated_model(model, full, "some")


def test_code_of_a_stage_is_what_it_imports():
    """The key of a stage has the code the stage uses: its module and what that imports."""
    from dfgx import provenance
    from dfgx.pipeline import manifest
    from dfgx.pipeline.stages import STAGES

    def rels(name):
        return {p.relative_to(provenance.BASE).as_posix() for p in manifest.code_files(STAGES[name])}

    files = {name: rels(name) for name in STAGES}
    for name, f in files.items():
        assert f"pipeline/stages/{name}.py" in f and "pipeline/stages/common.py" in f, name
        assert "pipeline/__main__.py" not in f and "pipeline/run.py" not in f, name
    # the computational stages do not depend on the tables, the figures or the statistics of s11
    for name in ("s01_data", "s02_facts", "s03_heuristics", "s04_kmin", "s05_frontier", "s06_knee",
                 "s07_equal_budget", "s08_fitness", "s09_entropia", "s10_nesting", "s13_runtime"):
        assert not any(r.startswith(("figures/", "report/")) for r in files[name]), name
        assert "stats/analysis.py" not in files[name] and "stats/quality.py" not in files[name], name
    assert "exact/milp.py" in files["s04_kmin"] and "heuristics/greedy.py" not in files["s04_kmin"]
    assert "heuristics/edmonds.py" in files["s03_heuristics"] and "frontier/front.py" not in files["s03_heuristics"]
    assert {"frontier/front.py", "frontier/knee.py", "frontier/windows.py"} <= files["s05_frontier"]
    assert {"quality/fitness.py", "quality/runner.py", "quality/worker.py", "quality/xes.py"} <= files["s08_fitness"]
    assert "quality/entropia/runner.py" in files["s09_entropia"] and "quality/entropia/runner.py" not in files["s08_fitness"]
    assert {"stats/posthoc.py", "stats/ranks.py", "diagnostics.py"} <= files["s13_runtime"]
    assert {"stats/analysis.py", "stats/quality.py", "report/cells.py", "report/tables/common.py"} <= files["s11_analysis"]
    assert "report/macros.py" not in files["s11_analysis"] and "figures/inputs.py" in files["s12_fig_inputs"]
    # the figure modules are loaded by name: CODE_EXTRA of s14_tables_figures
    assert {"report/macros.py", "report/tables/pareto.py", "figures/knee_box.py", "figures/pareto_grid.py"} <= files["s14_tables_figures"]
    assert files["s14_tables_figures"] | files["s11_analysis"] | files["s12_fig_inputs"] <= files["s15_verify"]
    assert len({manifest.code_hash(m) for m in STAGES.values()}) == len(STAGES)


def test_imports_are_found_in_the_source(tmp_path):
    from dfgx import provenance

    base = provenance.BASE
    found = provenance.imports(base / "pipeline" / "stages" / "s13_runtime.py")
    rel = {p.relative_to(base).as_posix() for p in found}
    assert {"diagnostics.py", "exact/__init__.py", "heuristics/__init__.py", "heuristics/greedy.py", "io/tgf.py", "provenance.py",
            "stats/posthoc.py", "stats/ranks.py", "pipeline/config.py", "pipeline/stages/common.py",
            "pipeline/stages/s06_knee.py", "pipeline/stages/s03_heuristics.py"} == rel
    # "from . import fmt" is the module report/fmt.py, "from .cells import ..." the module cells.py
    rel = {p.relative_to(base).as_posix() for p in provenance.imports(base / "report" / "cells.py")}
    assert rel == {"report/fmt.py"}
    assert provenance.package_hash("exact") != provenance.package_hash("heuristics", "model.py")
    with pytest.raises(ValueError):
        provenance.package_files("no_such_package")
