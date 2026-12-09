"""The evaluator of dfgx reproduces the fitness of the legacy evaluator on the real logs.

Golden data: ``data/quality_fitness_legacy.csv`` (see ``data/README.md``): models of the code
that preceded dfgx and their fitness of the whole log. The mean fitness of the traces (the
measure of the article) is checked against pm4py's own fitness of each trace. The event logs
are not in the repository (``data/event_logs`` or ``DFGX_EVENT_LOGS``); a test is skipped when
its log is missing.
"""
import csv
from collections import defaultdict
from functools import cache
from pathlib import Path

import pytest

from conftest import LOGS_DIR, pm4py_trace_fitness

from dfgx.io.tgf import model_hash, read_tgf
from dfgx.quality import GateError, alignment_fitness, check_log_matches_dfg, check_model, load_log, read_variants

REPO = Path(__file__).resolve().parents[2]
ROWS = list(csv.DictReader(open(Path(__file__).parent / "data/quality_fitness_legacy.csv", newline="")))
BY_LOG = defaultdict(list)
for r in ROWS:
    BY_LOG[r["dataset"]].append(r)
SLOW = {"BPIC_2012", "Hospital_Billing", "Road_Traffic", "BPIC_2015_Mun1", "Hospital_Log_2011"}
# what the reader finds in the logs: variants, traces, kept events
FACTS = {"UTI_Cases": (50, 1650, 6973), "CCC_2019": (20, 20, 697), "Sepsis_Cases": (846, 1050, 15214),
         "BPIC_2020": (1478, 7065, 86581), "BPIC_2012": (4366, 13087, 262200),
         "Hospital_Billing": (1020, 100000, 451359), "Road_Traffic": (231, 150370, 561470),
         "BPIC_2015_Mun1": (1170, 1199, 52217), "Hospital_Log_2011": (981, 1143, 150291)}


def needs_log(name):
    return pytest.mark.skipif(not (LOGS_DIR / BY_LOG[name][0]["log_file"]).exists(),
                              reason=f"event log of {name} not in data/event_logs")


@cache
def log(name):
    r = BY_LOG[name][0]
    return load_log(LOGS_DIR / r["log_file"], REPO / f"data/dfgs/real-life/{r['dfg']}-full.tgf",
                    keep_lifecycle=r["keep_lifecycle"] or None)


PARAMS = [pytest.param(name, marks=[needs_log(name)] + ([pytest.mark.slow] if name in SLOW else []))
          for name in BY_LOG]


@pytest.mark.parametrize("name", PARAMS)
def test_fitness_equals_the_legacy_evaluator(name):
    variants, report, full, _ = log(name)            # the log-DFG gate passed
    assert (len(variants), report.traces, report.events) == FACTS[name]
    assert report.events_without_name == report.empty_traces == report.events_outside_traces == 0
    for r in BY_LOG[name]:
        model, _ = read_tgf(REPO / r["model_file"])
        assert model_hash(model) == r["model_hash"]
        check_model(model, full)
        f = alignment_fitness(variants, model)
        assert f.log_fitness == pytest.approx(float(r["fitness_legacy"]), abs=1e-12), r["algorithm"]
        # the measure of the article: the mean fitness of the traces, as pm4py reports it per trace
        assert f.trace_fitness == pytest.approx(pm4py_trace_fitness(variants, model), abs=1e-12), r["algorithm"]


@needs_log("CCC_2019")
def test_ccc_needs_the_lifecycle_filter():
    r = BY_LOG["CCC_2019"][0]
    variants, report = read_variants(LOGS_DIR / r["log_file"])
    assert report.events == 2 * 697                 # start and complete events
    full, _ = read_tgf(REPO / f"data/dfgs/real-life/{r['dfg']}-full.tgf")
    with pytest.raises(GateError):
        check_log_matches_dfg(variants, full)


@needs_log("Sepsis_Cases")
def test_a_log_of_another_process_fails_the_gate():
    variants, _, _, _ = log("Sepsis_Cases")
    full, _ = read_tgf(REPO / "data/dfgs/real-life/Logboek-3-casus-UWI-full.tgf")
    with pytest.raises(GateError):
        check_log_matches_dfg(variants, full)
