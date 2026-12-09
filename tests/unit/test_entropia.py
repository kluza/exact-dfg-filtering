"""Entropia inputs and output parsing (dfgx.quality.entropia); no Java needed."""
import json
import xml.etree.ElementTree as ET
from collections import Counter

import pytest

from dfgx.model import DFG, Edge, Vertex
from dfgx.quality import read_variants
from dfgx.quality.entropia import (COLUMNS, EntropiaSetup, EntropiaSetupError, blank_silent_labels, lookup,
                                   parse_output, write_csv, write_model_pnml, write_variant_xes)
from dfgx.quality.entropia.inputs import dfg_pnml
from dfgx.quality.entropia.runner import rounded

S, T = "|>", "[]"


def dfg(edges, names=("a", "b", "c")):
    return DFG([Vertex(x) for x in (S, *names, T)], [Edge(Vertex(u), Vertex(v), w) for u, v, w in edges])


MODEL = dfg([(S, "a", 4), ("a", "b", 3), ("a", "c", 1), ("c", "b", 1), ("b", T, 4), ("b", "b", 2)])


def test_variant_xes_round_trip(tmp_path):
    variants = Counter({("a", "b"): 3, ("a", "c", "b"): 1, ("x & y", "<b>"): 2})
    p = write_variant_xes(variants, tmp_path / "v.xes")
    back, rep = read_variants(p)
    assert back == Counter({v: 1 for v in variants}) and rep.traces == 3
    with pytest.raises(ValueError):
        write_variant_xes(variants, tmp_path / "v.xes.gz")


def test_dfg_pnml_is_the_state_machine_of_the_dfg(tmp_path):
    text = dfg_pnml(MODEL)
    assert text == dfg_pnml(DFG(list(MODEL.vertices)[::-1], list(MODEL.edges)[::-1]))   # deterministic
    root = ET.fromstring(text.encode())
    places = {p.get("id"): p.findtext("name/text") for p in root.iter("place")}
    labels = {t.get("id"): t.findtext("name/text") for t in root.iter("transition")}
    arcs = [(a.get("source"), a.get("target")) for a in root.iter("arc")]
    assert sorted(places.values()) == sorted(["a", "b", "c", S, T])
    assert sorted(labels.values()) == ["", "a", "b", "b", "b", "c"]          # one transition per edge
    assert [p.get("id") for p in root.iter("place") if p.find("initialMarking") is not None] == ["p_start"]
    by_name = {v: k for k, v in places.items()}
    assert all(list(a.attrib) == ["id", "source", "target"] for a in root.iter("arc"))   # positional in jbpt
    silent = [t for t, lab in labels.items() if lab == ""]
    assert (by_name["b"], silent[0]) in arcs and (silent[0], by_name[T]) in arcs
    info = write_model_pnml(MODEL, tmp_path / "m.pnml")
    assert info == {"places": 5, "transitions": 6, "silent": 1}
    with pytest.raises(ValueError):
        dfg_pnml(dfg([(S, T, 1), (S, "a", 1), ("a", T, 1)], names=("a",)))


PNML_PM4PY = """<?xml version='1.0' encoding='UTF-8'?>
<pnml><net id="n" type="http://www.pnml.org/version-2009/grammar/pnmlcoremodel"><page id="p">
<transition id="t1"><name><text>a</text></name></transition>
<transition id="t2"><name><text>[]</text></name><toolspecific tool="ProM" version="6.4" activity="$invisible$" localNodeID="x"/></transition>
<transition id="t3"><name><text>a-&gt;b</text></name><toolspecific tool="ProM" invisible="true"/></transition>
</page></net></pnml>"""


def test_blank_silent_labels():
    out, n = blank_silent_labels(PNML_PM4PY)
    root = ET.fromstring(out.encode())
    assert n == 2 and [t.findtext("name/text") or "" for t in root.iter("transition")] == ["a", "", ""]
    assert blank_silent_labels(out)[0] == out


STDOUT_OK = """Automaton RET has 6 states and 12 transitions.
Automaton REL has 93 states and 125 transitions.
Number of states in : REL is 578
Number of states in : RET is 18
Automaton INT has 418 states and 1382 transitions.
A largest eigenvalue of the adjacency matrix of RET is 5.02968623302827.
A largest eigenvalue of the adjacency matrix of INT is 4.793056386222946.
Precision: 0.9529533581535454.
"""
STDERR_OK = ("[dense-eig] n=18 lambda=5.02968623302827 method=commons-math perron=[1.0,11.0] "
             "cw=[5.02968623302627,5.029686233030927] cw_iterations=35 width=4.6567194544877566E-12 ms=15\n"
             "[dense-eig] n=418 lambda=4.793056386222946 method=commons-math perron=[1.0,11.0] "
             "cw=[4.7930563862229425,4.793056386227096] cw_iterations=68 width=4.1531222905177856E-12 ms=704\n")


def test_parse_ok():
    r = parse_output(STDOUT_OK, STDERR_OK, 0)
    assert r["status"] == "ok" and r["precision"] == 0.9529533581535454
    assert (r["lambda_ret"], r["lambda_int"]) == (5.02968623302827, 4.793056386222946)
    assert r["precision_check"] == pytest.approx(r["precision"], abs=1e-15)
    assert (r["states_ret"], r["transitions_ret"], r["states_int"], r["states_rel"]) == (6, 12, 418, 578)
    assert r["eig_sizes"] == [18, 418] and r["eig_methods"] == ["commons-math"] * 2
    assert r["cw_width_max"] == pytest.approx(4.6567e-12, rel=1e-3)


def test_parse_statuses():
    assert parse_output(STDOUT_OK.replace("0.9529533581535454", "0.9"), STDERR_OK, 0)["status"] == "check_failed"
    empty = STDOUT_OK.replace("of INT is 4.793056386222946", "of INT is 0.0").replace("0.9529533581535454", "0.0")
    r = parse_output(empty, "", 0)
    assert r["status"] == "empty_intersection" and r["precision"] == 0.0
    over = STDOUT_OK.replace("of INT is 4.793056386222946", "of INT is 6.0").replace("0.9529533581535454",
                                                                                   "1.1929134479480566")
    assert parse_output(over, "", 0)["status"] == "invalid"
    neg = STDOUT_OK.replace("of INT is 4.793056386222946", "of INT is -1.0").replace("0.9529533581535454", "-0.2")
    assert parse_output(neg, "", 0)["status"] == "invalid"
    assert parse_output("", "[dense-eig] n=7000 exceeds entropia.dense.maxn=6000; aborting", 3)["status"] == "too_large"
    r = parse_output("", "[dense-eig] FAILED n=20: dgeev value 3 outside [1, 2]", 4)
    assert r["status"] == "eig_failed" and "outside" in r["detail"]
    assert parse_output("Precision: 0.5.", "", 0)["status"] == "error"          # no eigenvalues printed
    assert parse_output(STDOUT_OK + "Debug this!", "", 0)["status"] == "error"
    assert parse_output(STDOUT_OK, "Exception", 1)["status"] == "error"
    rounding = STDOUT_OK.replace("of INT is 4.793056386222946", "of INT is 5.029686233028274").replace(
        "0.9529533581535454", "1.0000000000000007")
    assert parse_output(rounding, "", 0)["status"] == "ok"                     # rounding above 1 is kept


def test_precision_is_capped_and_rounded():
    r = rounded({"status": "ok", "precision": 0.9999999999999996})
    assert (r["precision"], r["precision_raw"]) == (1.0, 0.9999999999999996)
    a, b = rounded({"precision": 0.7370336344715146}), rounded({"precision": 0.7370336344715152})
    assert a["precision"] == b["precision"] == 0.737033634             # equal up to the last bits
    assert rounded({"precision": 1.0000000000000007})["precision"] == 1.0
    assert rounded(rounded({"precision": 0.25}))["precision_raw"] == 0.25
    assert rounded({"status": "timeout"}) == {"status": "timeout"}


def test_lookup_and_csv(tmp_path):
    key = {"model_hash": "m", "log_hash": "l"}
    rows = [dict(key, status="timeout", timeout_s=60), dict(key, status="error")]
    assert lookup(rows, key, 60)["status"] == "timeout" and lookup(rows, key, 120) is None
    rows.append(dict(key, status="too_large"))
    assert lookup(rows, key, 120)["status"] == "too_large"
    rows.append(dict(key, status="ok", precision=0.5, eig_sizes=[3, 4], labels={"dataset": "d"}))
    assert lookup(rows, key, None)["precision"] == 0.5
    p = write_csv(rows, tmp_path / "out" / "entropia.csv", label_columns=("dataset",))
    lines = p.read_text().splitlines()
    assert lines[0] == ",".join(["dataset"] + COLUMNS) and len(lines) == 5
    assert all(len(next(iter([ln.split(",")]))) >= len(COLUMNS) for ln in lines)
    assert '"[3, 4]"' in lines[-1] and not list(tmp_path.glob("out/*.tmp"))


def test_setup_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("DFGX_ENTROPIA_DIR", raising=False)
    with pytest.raises(EntropiaSetupError):
        EntropiaSetup.locate(None, tmp_path)
    with pytest.raises(EntropiaSetupError, match="build_info"):
        EntropiaSetup.locate(tmp_path, tmp_path, java="java")
    (tmp_path / "build_info.json").write_text(json.dumps({"jar": "x.jar", "jar_sha256": "0",
                                                          "entropia_files_sha256": {}}))
    (tmp_path / "x.jar").write_bytes(b"jar")
    with pytest.raises(EntropiaSetupError, match="does not match"):
        EntropiaSetup.locate(tmp_path, tmp_path, java="java")
