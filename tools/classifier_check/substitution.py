"""The tests of the equal-size table and of the knee table with BPIC 2012 and BPIC 2017 read with the
name-and-lifecycle classifier (a robustness check of the article).

Replaces the trace fitness of the models of the two logs (with the self-loop setting of the article,
``[evaluation] self_loops``) by the values of classifier_check.py and recomputes W/T/L, the exact Wilcoxon test and
Holm's correction for the optimal DFG of equal size and for the knee DFGs (OKnee3 and OKnee4, with Holm also over
the comparisons of both, as in the knee table) against each heuristic.

    uv run python tools/classifier_check/substitution.py results/pipeline/full results/classifier

Output in the classifier folder: substitution.csv (one row per comparison, heuristic and reading)
and substitution_numbers.tex, the numbers of the check as LaTeX
macros (with the name-and-lifecycle values): ``SubEqbPHolmMax`` (largest Holm-adjusted p at equal
size), ``Sub<Knee>vs<Heuristic>PHolmAll`` and ``…Wins`` (Holm over the ten knee comparisons; knee
``OKneeThree`` or ``OKneeFour``, heuristic ``G``, ``TWE``, ``TWEG``, ``SMf``, ``SMfG``) and
``Sub<Knee>Greedy…`` / ``Sub<Knee>Plain…`` with ``PHolmAllMin/Max`` and ``WinsMin/Max`` over the
Greedy-pruned heuristics (G, TWE+G, SMf+G) and over TWE and SMf.
"""
from __future__ import annotations

import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path

from dfgx.pipeline.config import load
from dfgx.report import fmt
from dfgx.report.macros import MODEL_NAMES
from dfgx.stats.posthoc import holm, signed_rank

FAMILIES = ("G", "TWE", "TWE+G", "SMf", "SMf+G")
GROUPS = {"Greedy": ("G", "TWE+G", "SMf+G"), "Plain": ("TWE", "SMf")}
KNEES = (("knee", "OKnee3"), ("knee4", "OKnee4"))


def _fraction(v) -> Fraction:
    return Fraction(v["fraction"]) if isinstance(v, dict) else Fraction(v)


def tests(fit: dict, control) -> dict:
    out = {}
    for h in FAMILIES:
        logs = [g for g in fit if h in fit[g] and control(g, h) in fit[g]]
        xs = [fit[g][control(g, h)] for g in logs]
        ys = [fit[g][h] for g in logs]
        d = [x - y for x, y in zip(xs, ys)]
        out[h] = {"n": len(d), "wins": sum(v > 0 for v in d), "ties": sum(v == 0 for v in d),
                  "losses": sum(v < 0 for v in d), "p": signed_rank(xs, ys).p_value}
    adjusted = holm({h: v["p"] for h, v in out.items()})
    for h in out:
        out[h]["p_holm"] = adjusted[h]
    return out


def numbers(res: dict, adjusted: dict) -> dict[str, str]:
    """The macros of the substituted reading (see the module docstring)."""
    out = {"SubEqbPHolmMax": fmt.pvalue(max(t["p_holm"] for t in res["equal size"].values()))}
    for comparison, slot in KNEES:
        if comparison not in res:
            continue
        name = "Sub" + MODEL_NAMES[slot]
        for h, t in res[comparison].items():
            out[f"{name}vs{MODEL_NAMES[h]}PHolmAll"] = fmt.pvalue(adjusted[comparison, h])
            out[f"{name}vs{MODEL_NAMES[h]}Wins"] = fmt.integer(t["wins"])
        for group, hs in GROUPS.items():
            ps = [adjusted[comparison, h] for h in hs]
            wins = [res[comparison][h]["wins"] for h in hs]
            out[f"{name}{group}PHolmAllMin"], out[f"{name}{group}PHolmAllMax"] = fmt.pvalue(min(ps)), fmt.pvalue(max(ps))
            out[f"{name}{group}WinsMin"], out[f"{name}{group}WinsMax"] = fmt.integer(min(wins)), fmt.integer(max(wins))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", type=Path, help="results folder of the pipeline (with s11_analysis)")
    ap.add_argument("classifier", type=Path, help="output folder of classifier_check.py")
    ap.add_argument("--root", type=Path, default=Path("."))
    a = ap.parse_args()
    policy = load(a.root, "full").section("evaluation")["self_loops"]
    values = json.loads((a.results / "s11_analysis" / "values.json").read_text())
    fit = {g: {s: _fraction(x["fitness"]["value"]) for s, x in slots.items() if x["fitness"]["value"] is not None}
           for g, slots in values.items()}
    k_of = {g: {s: x["k"] for s, x in slots.items()} for g, slots in values.items()}
    # the name-and-lifecycle value of a model, by its hash: a slot takes the value of its own model, whatever
    # the slot was called when classifier_check.py ran (OKnee4 and k36 on BPIC 2012 are the same model)
    lifecycle = {}
    for r in csv.DictReader(open(a.classifier / "classifier_check.csv")):
        if r["reading"] == "name+lifecycle" and r["self_loops"] == policy:
            lifecycle.setdefault(r["dataset"], {})[r["model_hash"]] = Fraction(r["trace_fitness"])

    def lc(g, s, f):
        if g not in lifecycle:
            return f                                   # a log read with the activity name only
        h = values[g][s]["model_hash"]
        if h not in lifecycle[g]:
            raise SystemExit(f"{g}, {s}: no name-and-lifecycle value for model {h[:12]} in classifier_check.csv "
                             "(run classifier_check.py without --from-csv)")
        return lifecycle[g][h]
    substituted = {g: {s: lc(g, s, f) for s, f in slots.items()} for g, slots in fit.items()}

    def equal_size(g, h):
        name = f"k{k_of[g][h]}"
        if name in values[g]:
            return name
        return "OKnee3" if values[g].get("OKnee3", {}).get("k") == k_of[g][h] else "OM"

    rows, macros = [], {}
    for reading, data in (("name", fit), ("name+lifecycle on BPIC 2012 and 2017", substituted)):
        res = {"equal size": tests(data, equal_size)}
        for name, slot in KNEES:
            if any(slot in v for v in data.values()):
                res[name] = tests(data, lambda g, h, slot=slot: slot)
        # Holm over the comparisons of both knee DFGs (as in the knee table of the article)
        both = {(c, h): t["p"] for c, ts in res.items() if c != "equal size" for h, t in ts.items()}
        adjusted = holm(both) if both else {}
        if data is substituted:
            macros = numbers(res, adjusted)
        for comparison, ts in res.items():
            for h, t in ts.items():
                rows.append({"comparison": comparison, "reading": reading, "heuristic": h, "n": t["n"],
                             "wins": t["wins"], "ties": t["ties"], "losses": t["losses"],
                             "p": float(t["p"]), "p_holm": float(t["p_holm"]),
                             "p_holm_knees": float(adjusted[comparison, h]) if (comparison, h) in adjusted else ""})
    with open(a.classifier / "substitution.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.classifier / "substitution_numbers.tex").write_text(
        "% Generated by tools/classifier_check/substitution.py; do not edit.\n"
        + "".join(rf"\newcommand{{\{n}}}{{{v}}}" + "\n" for n, v in sorted(macros.items())))
    for r in rows:
        both = f"  p_Holm (both knees) {r['p_holm_knees']:.4f}" if r["p_holm_knees"] != "" else ""
        print(f"{r['comparison']:10s} {r['heuristic']:6s} {r['reading']:38s} "
              f"{r['wins']}/{r['ties']}/{r['losses']}  p_Holm {r['p_holm']:.4f}{both}")


if __name__ == "__main__":
    main()
