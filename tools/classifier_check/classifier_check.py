"""Event classifier on BPIC 2012 and BPIC 2017 (a robustness check of the article).

These are the only logs whose DFGs of [1] merge several lifecycle transitions of an activity
(schedule, start, complete, ...): the DFG is built with the activity name as the classifier,
which is also the classifier of the pipeline. With a classifier that includes the lifecycle
transition, only the events of one transition can match an activity of the DFG ('complete'; the
others become log moves). This tool evaluates every model of the two logs in a results folder of
the pipeline (the heuristics, OPT(k_min), the knee DFGs OPT(k*_3) and OPT(k*_4) and the optima at
the heuristics' budgets) under both readings of the log, without the self-loops (the setting of
the article and of [1], ``[evaluation] self_loops``) and with the self-loops of the full DFG
restored, with the fitness of the pipeline (pm4py alignments on the DFG, mean trace fitness).

    uv run python tools/classifier_check/classifier_check.py results/pipeline/full --out results/classifier
    uv run python tools/classifier_check/classifier_check.py results/pipeline/full --out results/classifier --from-csv

Output in --out: classifier_check.csv (one row per model, reading and self-loop setting),
log_moves.csv (events per log and those that the name-and-lifecycle reading turns into log
moves), equal_size.csv (F(OPT(k_H)) - F(H) per heuristic under each reading),
table_classifier.tex and classifier_numbers.tex (the numbers of the check as LaTeX macros).
Before anything is written, the name reading is checked against the pipeline: the log must induce
the full DFG, and the fitness of every model must equal the value of s08_fitness.
--from-csv reuses the fitness values of an earlier run in --out and only rewrites the other
files (the logs are read again only when log_moves.csv is missing; no alignments). A model
without its own row (e.g. OKnee4 in a run made before it existed) takes the values of the row
with the same model hash (the canonical optimum at the same budget). The event logs are read
from the paths in config/datasets.toml (DFGX_EVENT_LOGS as in the pipeline).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path

from dfgx.pipeline.config import load
from dfgx.report import fmt
from dfgx.report.datasets import DATASETS

LOGS = ("BPIC-2012", "BPIC-2017-Application-log")
LABELS = {"BPIC-2012": "BPIC 2012", "BPIC-2017-Application-log": "BPIC 2017"}
READINGS = ("name", "name+lifecycle")
POLICIES = ("none", "restore")
POLICY_LABELS = {"none": "without", "restore": "restored"}
HEURISTICS = ("G", "TWE", "TWE+G", "SMf", "SMf+G")
REFERENCES = (("OM", r"$\mathrm{OPT}(k_{\min})$"), ("OKnee3", r"$\mathrm{OPT}(k^*_3)$"),
              ("OKnee4", r"$\mathrm{OPT}(k^*_4)$"))
KNEES = ("OKnee3", "OKnee4")
LIFECYCLE = "name+lifecycle"


def events(path: Path):
    """The traces of an XES log as tuples of (activity name, lifecycle transition or None)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    root, cur = None, []
    with opener(path, "rb") as fh:
        for ev, el in ET.iterparse(fh, events=("start", "end")):
            tag = el.tag.rsplit("}", 1)[-1]
            if ev == "start":
                if root is None:
                    root = el
                if tag == "trace":
                    cur = []
                continue
            if tag == "event":
                name = life = None
                for ch in el:
                    key = ch.attrib.get("key")
                    if key == "concept:name":
                        name = ch.attrib.get("value", "").strip()
                    elif key == "lifecycle:transition":
                        life = ch.attrib.get("value", "").lower()
                if name is not None:              # as the reader of the pipeline: events without a name are dropped
                    cur.append((name, life))
                el.clear()
            elif tag == "trace":
                if cur:
                    yield tuple(cur)
                el.clear()
                root.clear()


def readings(path: Path) -> tuple[dict[str, Counter], dict[str, int]]:
    """Variants under the two classifiers: the activity name, and name plus lifecycle transition
    (an event matches its activity in the DFG only if its transition is 'complete' or absent),
    and the counts of events and of events that the second reading turns into log moves."""
    tr = Counter(events(path))
    out = {r: Counter() for r in READINGS}
    n_events = n_moves = 0
    for t, n in tr.items():
        out["name"][tuple(a for a, _ in t)] += n
        out[LIFECYCLE][tuple(a if life in (None, "complete") else f"{a}#{life}" for a, life in t)] += n
        n_events += n * len(t)
        n_moves += n * sum(1 for _, life in t if life not in (None, "complete"))
    return out, {"events": n_events, "log_moves": n_moves}


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compute(cfg, slots: list[dict], results: Path) -> tuple[list[dict], list[dict]]:
    """Trace fitness of every slot of the two logs under both readings and both self-loop settings."""
    from dfgx.io.tgf import read_tgf
    from dfgx.pipeline.stages.slots import evaluated_model
    from dfgx.quality.checks import check_log_matches_dfg
    from dfgx.quality.fitness import alignment_fitness

    datasets = {ds.id: ds for ds in cfg.datasets}
    rows, moves = [], []
    for ds_id in LOGS:
        ds = datasets[ds_id]
        variants, counts = readings(cfg.log_path(ds))
        moves.append({"dataset": ds_id, **counts})
        full = read_tgf(cfg.path(ds.dfg))[0]
        check_log_matches_dfg(variants["name"], full)      # the name reading is the log of the pipeline
        for s in (s for s in slots if s["dataset"] == ds_id):
            model = read_tgf(results / s["path"])[0]
            for policy in POLICIES:
                m = evaluated_model(model, full, policy)
                for reading in READINGS:
                    rows.append({"dataset": ds_id, "slot": s["slot"], "kind": s["kind"], "k": s["k"],
                                 "model_hash": s["model_hash"], "reading": reading, "self_loops": policy,
                                 "trace_fitness": alignment_fitness(variants[reading], m).trace_fitness})
            print(ds_id, s["slot"], flush=True)
    return rows, moves


def count_moves(cfg) -> list[dict]:
    datasets = {ds.id: ds for ds in cfg.datasets}
    return [{"dataset": ds_id, **readings(cfg.log_path(datasets[ds_id]))[1]} for ds_id in LOGS]


def lookup(rows: list[dict], slots: list[dict]):
    """``value(dataset, slot, reading, policy)``: the trace fitness of a slot, from its own row or
    from the row of a model with the same hash."""
    # through str(): the same fraction from a fresh run (floats) and from the CSV file of an earlier one
    by_slot = {(r["dataset"], r["slot"], r["reading"], r["self_loops"]): Fraction(str(r["trace_fitness"])) for r in rows}
    by_hash = {(r["dataset"], r["model_hash"], r["reading"], r["self_loops"]): Fraction(str(r["trace_fitness"]))
               for r in rows}
    hash_of = {(s["dataset"], s["slot"]): s["model_hash"] for s in slots}

    def value(ds, slot, reading, policy):
        key = (ds, slot, reading, policy)
        if key in by_slot:
            return by_slot[key]
        h = hash_of.get((ds, slot))
        return by_hash.get((ds, h, reading, policy)) if h else None
    return value


def differences_from_pipeline(rows: list[dict], results: Path, policy: str) -> list[str]:
    """The rows of the name reading whose trace fitness differs from that of the pipeline for the same
    model (``fitness.csv`` of s08_fitness for the self-loop setting of the article, ``fitness_alt.csv``
    for the other one)."""
    problems = []
    for name, wanted in (("fitness.csv", True), ("fitness_alt.csv", False)):
        path = results / "s08_fitness" / name
        if not path.exists():
            continue
        ours = {(r["dataset"], r["model_hash"]): Fraction(int(r["trace_fitness_num"]), int(r["trace_fitness_den"]))
                for r in csv.DictReader(open(path)) if r["status"] == "ok"}
        for r in rows:
            key = (r["dataset"], r["model_hash"])
            if r["reading"] == "name" and (r["self_loops"] == policy) == wanted and key in ours \
                    and abs(Fraction(str(r["trace_fitness"])) - ours[key]) > Fraction(1, 10 ** 12):
                problems.append(f"{r['dataset']} {r['slot']} ({r['self_loops']}): {r['trace_fitness']}, "
                                f"the pipeline has {float(ours[key])}")
    return problems


def table(value, order: tuple[str, str]) -> str:
    cols = [(ds, p, r) for ds in LOGS for p in order for r in READINGS]
    article, other = order
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{Trace fitness on BPIC 2012 and BPIC 2017 under two event classifiers: the activity name "
             r"(N, as for the DFG) and the activity name with the lifecycle transition (N+L, only \emph{complete} "
             r"events match an activity of the DFG), " + _policy_text(article, other) + "}",
             r"\label{tab:classifier}", r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{LABELS[d]}}}" for d in LOGS) + r" \\",
             r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{POLICY_LABELS[p]}}}" for _ in LOGS for p in order) + r" \\",
             "Model & " + " & ".join("N" if r == "name" else "N+L" for _, _, r in cols) + r" \\", r"\midrule"]
    for slot, label in [(h, h) for h in HEURISTICS] + list(REFERENCES):
        cells = []
        for ds, p, r in cols:
            v = value(ds, slot, r, p)
            cells.append("---" if v is None else fmt.decimal(v, 2))
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def _policy_text(article: str, other: str) -> str:
    text = {"none": r"without self-loops", "restore": r"with the self-loops of the full DFG restored"}
    return (text[article] + r" (as in~\cite{chapelacampa2022efficient} and in the main text) and "
            + text[other] + ".") if article == "none" else (text[article] + r" (the setting of the main text) and "
                                                             + text[other] + r" (as in~\cite{chapelacampa2022efficient}).")


def numbers(value, k_of: dict, moves: list[dict], policy: str) -> dict[str, str]:
    """The numbers of the check under the name-and-lifecycle reading and the self-loop setting of
    the article (``ClsBpicTwelve…``, ``ClsBpicSeventeen…``):

    * ``…LogMoves``: share of the events that this reading turns into log moves;
    * ``…EqbDiffMax``: largest |F(OPT(k_H)) - F(H)| over the five heuristics [pp];
    * ``…FitMin`` / ``…FitMax``: smallest and largest trace fitness over all models of the log;
    * ``…LossMax``: largest amount [pp] by which an optimal DFG (of equal size or a knee DFG) fits
      worse than a heuristic DFG (0 when none does).
    """
    out = {}
    for ds in LOGS:
        slug = "Cls" + DATASETS[ds].slug

        def f(slot, ds=ds):
            return value(ds, slot, LIFECYCLE, policy)
        mv = next(m for m in moves if m["dataset"] == ds)
        out[slug + "LogMoves"] = fmt.percent(Fraction(int(mv["log_moves"]), int(mv["events"])), places=0)
        eq = [f(f"k{k_of[ds][h]}") - f(h) for h in HEURISTICS]
        out[slug + "EqbDiffMax"] = fmt.decimal(100 * max(abs(d) for d in eq), 1)
        fits = [v for v in (f(s) for s in [*HEURISTICS, "OM", *KNEES, *{f"k{k_of[ds][h]}" for h in HEURISTICS}])
                if v is not None]
        out[slug + "FitMin"], out[slug + "FitMax"] = fmt.decimal(min(fits), 2), fmt.decimal(max(fits), 2)
        losses = [f(h) - f(e) for h in HEURISTICS for e in (f"k{k_of[ds][h]}", *KNEES)]
        out[slug + "LossMax"] = fmt.decimal(100 * max([0, *losses]), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", type=Path, help="results folder of the pipeline (with s08_fitness)")
    ap.add_argument("--out", type=Path, default=Path("results/classifier"))
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--from-csv", action="store_true",
                    help="reuse classifier_check.csv in --out (no alignments); rewrite the table and the numbers")
    a = ap.parse_args()
    cfg = load(a.root, "full")
    policy = cfg.section("evaluation")["self_loops"]
    order = (policy, next(p for p in POLICIES if p != policy))
    slots = [s for s in csv.DictReader(open(a.results / "s08_fitness" / "slots.csv")) if s["dataset"] in LOGS]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.from_csv:
        rows = list(csv.DictReader(open(a.out / "classifier_check.csv")))
        moves_file = a.out / "log_moves.csv"
        moves = list(csv.DictReader(open(moves_file))) if moves_file.exists() else count_moves(cfg)
    else:
        rows, moves = compute(cfg, slots, a.results)
        write_csv(a.out / "classifier_check.csv", rows)
    problems = differences_from_pipeline(rows, a.results, policy)
    if problems:
        raise SystemExit("the name reading does not give the fitness of the pipeline:\n  " + "\n  ".join(problems))
    write_csv(a.out / "log_moves.csv", moves)
    value = lookup(rows, slots)
    k_of = {ds: {s["slot"]: int(s["k"]) for s in slots if s["dataset"] == ds} for ds in LOGS}
    eq = [{"dataset": ds, "heuristic": h, "k": k_of[ds][h], "reading": r, "self_loops": p,
           "diff": value(ds, f"k{k_of[ds][h]}", r, p) - value(ds, h, r, p)}
          for ds in LOGS for h in HEURISTICS for p in POLICIES for r in READINGS]
    write_csv(a.out / "equal_size.csv", [{**e, "diff": float(e["diff"])} for e in eq])
    (a.out / "table_classifier.tex").write_text(table(value, order))
    nums = numbers(value, k_of, moves, policy)
    (a.out / "classifier_numbers.tex").write_text(
        "% Generated by tools/classifier_check/classifier_check.py; do not edit.\n"
        + "".join(rf"\newcommand{{\{n}}}{{{v}}}" + "\n" for n, v in sorted(nums.items())))
    print("written to", a.out)


if __name__ == "__main__":
    main()
