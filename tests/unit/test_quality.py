"""Quality evaluation (dfgx.quality): XES variants, gates, alignment fitness, runner and cache."""
import gzip
import json
from collections import Counter
from fractions import Fraction

import pytest

from dfgx.model import DFG, Edge, Vertex
from dfgx.quality import (GateError, METRIC_VERSION, alignment_fitness, check_log_matches_dfg, check_model,
                          current_view, evaluate, induced_edges, load_log, read_rows, read_variants, run_fitness,
                          to_pm4py, variants_hash)
from dfgx.quality.runner import cache_key, lookup

S, T = "|>", "[]"


def xes(traces, extra=""):
    def event(name, life=None):
        attrs = "" if name is None else f'<string key="concept:name" value="{name}"/>'
        if life:
            attrs += f'<string key="lifecycle:transition" value="{life}"/>'
        return f"<event>{attrs}<date key=\"time:timestamp\" value=\"2020-01-01T00:00:00\"/></event>"
    body = "".join("<trace><string key=\"concept:name\" value=\"c\"/>" + "".join(event(*e) for e in t) + "</trace>"
                   for t in traces)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<log xes.version="1.0" xmlns="http://www.xes-standard.org/">'
            '<string key="concept:name" value="log"/>' + extra + body + "</log>")


TRACES = [[("a",), ("b",)]] * 3 + [[("a",), (" c ",), ("b",)]]          # names are stripped


def test_read_variants(tmp_path):
    p = tmp_path / "log.xes"
    p.write_text(xes(TRACES + [[(None,), ("a", "start"), ("a", "COMPLETE"), ("b",)], []]), encoding="utf-8")
    v, rep = read_variants(p)
    assert v == Counter({("a", "b"): 3, ("a", "c", "b"): 1, ("a", "a", "b"): 1})
    assert (rep.traces, rep.events, rep.events_without_name, rep.empty_traces) == (6, 12, 1, 1)
    v2, rep2 = read_variants(p, keep_lifecycle="complete")
    assert v2[("a", "b")] == 4 and rep2.events_filtered_lifecycle == 1      # 'start' dropped, others kept
    assert rep2.lifecycle_values == Counter({None: 11, "complete": 1, "start": 1})
    gz = tmp_path / "log.xes.gz"
    gz.write_bytes(gzip.compress(p.read_bytes()))
    assert read_variants(gz)[0] == v


def test_events_outside_traces_are_counted(tmp_path):
    p = tmp_path / "log.xes"
    p.write_text(xes(TRACES, extra='<event><string key="concept:name" value="z"/></event>'), encoding="utf-8")
    v, rep = read_variants(p)
    assert rep.events_outside_traces == 1 and ("z",) not in {x[:1] for x in v}


def test_variants_hash_ignores_order():
    a = Counter({("a", "b"): 3, ("a", "c", "b"): 1})
    b = Counter({("a", "c", "b"): 1, ("a", "b"): 3})
    assert variants_hash(a) == variants_hash(b) != variants_hash(Counter({("a", "b"): 4}))


def dfg(edges, names=("a", "b", "c")):
    vs = [Vertex(x) for x in (S, *names, T)]
    return DFG(vs, [Edge(Vertex(u), Vertex(v), w) for u, v, w in edges])


VARIANTS = Counter({("a", "b"): 3, ("a", "c", "b"): 1})
FULL = dfg([(S, "a", 4), ("a", "b", 3), ("a", "c", 1), ("c", "b", 1), ("b", T, 4)])
MODEL = dfg([(S, "a", 4), ("a", "b", 3), ("b", T, 4), ("a", "c", 1), ("c", "b", 1)])


def test_log_gate():
    assert induced_edges(VARIANTS, S, T)[("a", "b")] == 3
    check_log_matches_dfg(VARIANTS, FULL)
    with pytest.raises(GateError, match="another weight"):
        check_log_matches_dfg(Counter({("a", "b"): 2, ("a", "c", "b"): 1}), FULL)
    with pytest.raises(GateError):
        check_log_matches_dfg(Counter({("a", "b"): 3, ("a", "c", "b"): 1, (S, "b"): 1}), FULL)


def test_model_gate():
    check_model(MODEL, FULL)
    with pytest.raises(GateError, match="same weight"):
        check_model(dfg([(S, "a", 4), ("a", "b", 2), ("b", T, 4), ("a", "c", 1), ("c", "b", 1)]), FULL)
    with pytest.raises(GateError, match="vertices"):
        check_model(dfg([(S, "a", 4), ("a", "b", 3), ("b", T, 4)], names=("a", "b")), FULL)
    with pytest.raises(GateError, match="not sound"):
        check_model(dfg([(S, "a", 4), ("a", "b", 3), ("b", T, 4), ("a", "c", 1)]), FULL)


def test_to_pm4py():
    d, start, end = to_pm4py(MODEL)
    assert d == {("a", "b"): 3, ("a", "c"): 1, ("c", "b"): 1} and start == {"a": 4} and end == {"b": 4}
    with pytest.raises(ValueError):
        to_pm4py(dfg([(S, T, 1), (S, "a", 1), ("a", T, 1)], names=("a",)))


# model a -> b only (c not in the model): <a,b> x3 aligns for free, <a,c,b> needs one log move
LINE = DFG([Vertex(x) for x in (S, "a", "b", T)],
           [Edge(Vertex(S), Vertex("a"), 4), Edge(Vertex("a"), Vertex("b"), 3), Edge(Vertex("b"), Vertex(T), 4)])
# a sound spanning sub-DFG of FULL without a -> b: <a,b> needs a model move (c), bwc = (2 + 3) * 10 000
DETOUR = dfg([(S, "a", 4), ("a", "c", 1), ("c", "b", 1), ("b", T, 4)])


def test_alignment_fitness_by_hand():
    f = alignment_fitness(VARIANTS, LINE)
    # pm4py: a move costs 10 000; bwc = (trace length + shortest model path) * 10 000
    assert (f.cost, f.bwc) == (10000, 3 * 40000 + 50000)
    assert f.log_fitness_exact == Fraction(16, 17) and f.log_fitness == pytest.approx(16 / 17)
    assert f.trace_fitness_exact == Fraction(19, 20)                  # (3 * 1 + 0.8) / 4
    assert (f.n_variants, f.n_traces, f.metric_version) == (2, 4, METRIC_VERSION)
    assert alignment_fitness(VARIANTS, MODEL).log_fitness == 1.0


def test_run_fitness_in_a_subprocess_with_cache(tmp_path):
    cache = tmp_path / "quality.jsonl"
    r1 = run_fitness(LINE, VARIANTS, cache=cache, labels={"dataset": "toy", "algorithm": "line"})
    assert r1["status"] == "ok" and not r1["cached"] and r1["log_fitness"] == pytest.approx(16 / 17)
    assert r1["labels"] == {"dataset": "toy", "algorithm": "line"} and r1["pm4py_version"]
    r2 = run_fitness(LINE, VARIANTS, cache=cache)
    assert r2["cached"] and r2["log_fitness"] == r1["log_fitness"] and r2["cost"] == r1["cost"]
    r3 = run_fitness(LINE, VARIANTS, cache=cache, force=True)        # same model twice -> same fitness
    assert not r3["cached"] and (r3["cost"], r3["bwc"]) == (r1["cost"], r1["bwc"])
    rows = read_rows(cache)
    assert len(rows) == 2
    view = current_view(rows, [({}, LINE), ({}, MODEL)], variants_hash(VARIANTS))
    assert view[0]["log_fitness"] == r1["log_fitness"] and view[1] is None


def test_timeouts_and_errors_are_recorded(tmp_path):
    cache = tmp_path / "quality.jsonl"
    r = run_fitness(LINE, VARIANTS, cache=cache, timeout=0.001)
    assert r["status"] == "timeout"
    key = cache_key(LINE, variants_hash(VARIANTS))
    assert lookup(read_rows(cache), key, 0.001)["status"] == "timeout"     # not retried with the same limit
    assert lookup(read_rows(cache), key, 60) is None                       # retried with a longer one
    bad = dfg([(S, T, 1), (S, "a", 1), ("a", T, 1)], names=("a",))
    e = run_fitness(bad, Counter({("a",): 1}), cache=cache)
    assert e["status"] == "error" and "empty trace" in e["error"]
    assert lookup(read_rows(cache), cache_key(bad, variants_hash(Counter({("a",): 1}))), None) is None  # retried


def test_damaged_results_file(tmp_path):
    p = tmp_path / "quality.jsonl"
    p.write_text('{"status": "ok"}\n{not json\n')
    with pytest.raises(ValueError, match="line 2"):
        read_rows(p)


def test_load_log_and_evaluate(tmp_path):
    log = tmp_path / "log.xes"
    log.write_text(xes(TRACES), encoding="utf-8")
    tgf = tmp_path / "full.tgf"
    tgf.write_text("1 |>\n2 a\n3 b\n4 c\n5 []\n#\n1 2 4\n2 3 3\n2 4 1\n4 3 1\n3 5 4\n", encoding="utf-8")
    variants, rep, full, h = load_log(log, tgf)
    assert variants == VARIANTS and h == variants_hash(VARIANTS) and rep.traces == 4
    rows = evaluate([({"algorithm": "detour"}, DETOUR), ({"algorithm": "all"}, MODEL)], variants, full, h,
                    cache=tmp_path / "q.jsonl")
    assert [r["log_fitness"] for r in rows] == [pytest.approx(1 - 30000 / (3 * 50000 + 60000)), 1.0]
    with pytest.raises(GateError, match="vertices"):
        evaluate([({"algorithm": "line"}, LINE)], variants, full, h)
    with pytest.raises(GateError):
        evaluate([({"algorithm": "unsound"}, dfg([(S, "a", 4), ("a", "b", 3), ("b", T, 4), ("a", "c", 1)]))],
                 variants, full, h)
    json.loads(json.dumps(rep.as_dict()))
