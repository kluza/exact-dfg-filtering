"""Our G, TWE, TWE+G and SMf+G reproduce the published models of [1] edge by edge.

The published files are compared as sequences: same edges, same weights, same order and,
for TWE, the same repeated lines. This pins every tie-breaking rule of [1].
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dfgx.heuristics import (greedy, smf_candidates, smf_certificate, smf_dijkstra, smf_greedy, smf_published,
                             twe_edge_list, twe_graph, twe_greedy)
from dfgx.io.tgf import read_tgf, read_tgf_sequence

REPO = Path(__file__).resolve().parents[2]
REAL = REPO / "data/dfgs/real-life"
PUBLISHED = REPO / "data/paper-results/dfg"
LOGS = sorted(p.name.removesuffix("-full.tgf") for p in REAL.glob("*-full.tgf"))
# Our widest-path SMf breaks ties differently from Split Miner on these logs (documented, not used)
SMF_DIJKSTRA_DIFFERS = {"BPIC-2011", "BPIC-2014-Detail-Incident-Activity", "BPIC-2015-municipality-1",
                        "BPIC-2018", "BPIC-2020-Permit-Log", "Conformance-Checking-Challenge-2019"}


def seq(edges):
    return [(e.from_vertex.name, e.to_vertex.name, e.weight) for e in edges]


def outputs(log):
    full, _ = read_tgf(REAL / f"{log}-full.tgf")
    smf = smf_published(PUBLISHED / "splitminer-filtering" / f"{log}.tgf", full)
    return {
        "greedy": seq(greedy(full).edges),
        "two-ways-edmonds": seq(twe_edge_list(full)),
        "two-ways-edmonds-greedy": seq(twe_greedy(full).edges),
        "splitminer-filtering-greedy": seq(smf_greedy(smf).edges),
    }


def test_thirteen_logs():
    assert len(LOGS) == 13


@pytest.fixture(scope="module")
def all_outputs():
    return {log: outputs(log) for log in LOGS}


@pytest.mark.parametrize("log", LOGS)
@pytest.mark.parametrize("algorithm", ["greedy", "two-ways-edmonds", "two-ways-edmonds-greedy",
                                       "splitminer-filtering-greedy"])
def test_sequence_equals_published_model(all_outputs, log, algorithm):
    assert all_outputs[log][algorithm] == read_tgf_sequence(PUBLISHED / algorithm / f"{log}.tgf")


@pytest.mark.parametrize("log", LOGS)
def test_sizes_match_golden_table(log):
    golden = {(r["algorithm"], r["dataset"]): r for r in
              csv.DictReader(open(Path(__file__).parent / "data/ref1_heuristic_models.csv", newline=""))}
    full, _ = read_tgf(REAL / f"{log}-full.tgf")
    twe = twe_graph(full)
    row = golden[("two-ways-edmonds", log)]
    assert (twe.edge_count, twe.total_weight()) == (int(row["n_edges"]), int(row["weight"]))
    g = greedy(full)
    row = golden[("greedy", log)]
    assert (g.edge_count, g.total_weight()) == (int(row["n_edges"]), int(row["weight"]))


def _digest(out):
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("seed", ["0", "1"])
def test_outputs_do_not_depend_on_hash_seed(all_outputs, seed):
    code = (
        "import json, hashlib, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from test_ref1_heuristics import LOGS, outputs\n"
        "out = {log: outputs(log) for log in LOGS}\n"
        "print(hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest())\n")
    env = dict(os.environ, PYTHONHASHSEED=seed)
    res = subprocess.run([sys.executable, "-c", code, str(Path(__file__).parent)], env=env,
                         capture_output=True, text=True, check=True)
    assert res.stdout.strip() == _digest(all_outputs)


@pytest.mark.parametrize("log", LOGS)
def test_our_smf_differs_from_split_miner_only_on_tied_logs(log):
    full, _ = read_tgf(REAL / f"{log}-full.tgf")
    published = smf_published(PUBLISHED / "splitminer-filtering" / f"{log}.tgf", full)
    same = set(smf_dijkstra(full).edges) == set(published.edges)
    assert same == (log not in SMF_DIJKSTRA_DIFFERS)


# --- SMf certificate: the published SMf models are valid SMf results ---------------------

SMF_WITHOUT_TIES = {"BPIC-2019", "Hospital-Billing-Event-Log", "Logboek-3-casus-UWI",
                    "Road-Traffic-Fine-Management-Process"}


@pytest.mark.parametrize("log", LOGS)
def test_published_and_our_smf_are_valid_smf_results(log):
    full, _ = read_tgf(REAL / f"{log}-full.tgf")
    published = smf_published(PUBLISHED / "splitminer-filtering" / f"{log}.tgf", full)
    ours = smf_dijkstra(full)
    cert = smf_certificate(full, published)
    assert cert.valid, cert.reason
    assert smf_certificate(full, ours).valid
    # every untied slot forces its edge into any SMf result; differences stay among tied candidates
    assert cert.forced <= set(published.edges) and cert.forced <= set(ours.edges)
    assert set(published.edges) ^ set(ours.edges) <= cert.tied_candidates
    assert (cert.n_tied_slots == 0) == (log in SMF_WITHOUT_TIES)


@pytest.mark.parametrize("log", LOGS)
def test_smf_certificate_rejects_perturbed_models(log):
    full, _ = read_tgf(REAL / f"{log}-full.tgf")
    published = smf_published(PUBLISHED / "splitminer-filtering" / f"{log}.tgf", full)
    slots, _, _ = smf_candidates(full)
    candidates = {e for c in slots.values() for e in c}
    cert = smf_certificate(full, published)
    outsiders = [e for e in full.without_self_loops().edges if e not in candidates and e not in cert.frequent]
    if outsiders:                                       # an edge no slot can hold
        extra = max(outsiders, key=lambda e: (e.weight, e.from_vertex.name, e.to_vertex.name))
        assert not smf_certificate(full, published.with_edges([*published.edges, extra])).valid
    removable = sorted(cert.forced - cert.frequent, key=lambda e: (e.from_vertex.name, e.to_vertex.name))
    if removable:                                       # a forced edge cannot be left out
        assert not smf_certificate(full, published.with_edges(e for e in published.edges if e != removable[0])).valid
