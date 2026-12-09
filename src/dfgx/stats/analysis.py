"""Comparison of the exact models with the heuristics of [1].

One analysis per exact reference model (control; the article has two, the knee models OKnee3 and
OKnee4, which the pipeline passes as ``controls``; the default is OKnee3 alone).
Each takes the control and the five heuristics G, TWE, TWE+G, SMf and SMf+G over the logs on which all six
have a value (complete blocks; the other logs are listed with what is missing) and gives

* the Friedman test on the six models (mean ranks, χ²_F, Iman–Davenport F, Kendall's W);
* five exact Wilcoxon signed-rank tests, control vs each heuristic, two-sided, with Holm's
  correction over these five;
* per comparison: wins / ties / losses, median and mean of control − heuristic, the
  rank-biserial correlation, and bootstrap intervals over logs.

A check sentence for the text: whether the conclusions stay the same with Holm over all ten
comparisons (``holm_all``) when there are several controls; two controls are also described
against each other, not tested.
For Entropia precision on 7 logs no Wilcoxon test can survive Holm (smallest exact two-sided
p = 2/2⁷ ≈ 0.016 > 0.05/5), so ``tests="friedman"`` or ``"none"`` gives the description only.

Input: ``table[log][model]`` = value (``None`` or absent: missing). The result is a plain
dict for :func:`write_json`; p-values and mean ranks are also given as exact fractions
(``*_exact``), from which the tables and macros of the article are generated.
"""
from __future__ import annotations

import json
import math
import os
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Sequence

from .bootstrap import LEVEL, METHOD, N_BOOT, SEED, Interval, paired_bootstrap
from .effect_sizes import PairedSummary, paired_summary
from .friedman import FriedmanResult, friedman, nemenyi_cd
from .posthoc import SignedRankResult, holm, signed_rank
from .ranks import Number

CONTROLS = ("OKnee3",)
HEURISTICS = ("G", "TWE", "TWE+G", "SMf", "SMf+G")
TESTS = ("all", "friedman", "none")
Table = Mapping[str, Mapping[str, Number | None]]


def complete_blocks(table: Table, models: Sequence[str]) -> tuple[list[str], dict[str, list[str]]]:
    """Logs with a value for every model (sorted by name) and, for the others, the missing models.

    The order is fixed by the names, not by the table, because the bootstrap draws log
    positions: the same data in another order gives the same intervals.
    """
    logs, excluded = [], {}
    for log, row in sorted(table.items()):
        missing = [m for m in models if row.get(m) is None]
        if missing:
            excluded[log] = missing
        else:
            logs.append(log)
    return logs, excluded


def _num(x):
    if x is None:
        return None
    x = float(x)
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def _exact(x: Fraction | None) -> str | None:
    return None if x is None else str(x)


def friedman_json(res: FriedmanResult, models: Sequence[str], nemenyi_alpha: float | None = None) -> dict:
    out = {"n_logs": res.n_blocks, "k": res.k,
           "mean_ranks": {m: _num(r) for m, r in zip(models, res.mean_ranks)},
           "mean_ranks_exact": {m: _exact(r) for m, r in zip(models, res.mean_ranks)},
           "chi2": _num(res.statistic), "df": res.df, "p": _num(res.p_value),
           "tie_correction": _num(res.tie_correction),
           "iman_davenport_f": _num(res.iman_davenport), "iman_davenport_df": list(res.iman_davenport_df),
           "iman_davenport_p": _num(res.iman_davenport_p), "kendall_w": _num(res.kendall_w)}
    if nemenyi_alpha is not None:
        q, cd = nemenyi_cd(res.k, res.n_blocks, nemenyi_alpha)
        out["nemenyi"] = {"alpha": nemenyi_alpha, "q": q, "cd": cd}
    return out


def signed_rank_json(res: SignedRankResult) -> dict:
    return {"n_pairs": res.n_pairs, "n_zero": res.n_zero, "n": res.n, "t_plus": _num(res.t_plus),
            "t_minus": _num(res.t_minus), "statistic": _num(res.statistic), "alternative": res.alternative,
            "p": _num(res.p_value), "p_exact": _exact(res.p_value), "has_ties": res.has_ties}


def summary_json(s: PairedSummary) -> dict:
    return {"n": s.n, "wins": s.wins, "ties": s.ties, "losses": s.losses,
            "median_difference": _num(s.median_difference), "mean_difference": _num(s.mean_difference),
            "min_difference": _num(s.min_difference), "max_difference": _num(s.max_difference),
            "median_difference_exact": _exact(s.median_difference), "mean_difference_exact": _exact(s.mean_difference)}


def interval_json(iv: Interval) -> dict:
    return {"estimate": iv.estimate, "low": iv.low, "high": iv.high, "level": iv.level,
            "n_boot": iv.n_boot, "n_undefined": iv.n_undefined, "seed": iv.seed}


def compare(table: Table, x: str, y: str, logs: Sequence[str], *, test: bool, higher_is_better: bool,
            bootstrap: bool, n_boot: int, seed: int, level: float) -> dict:
    xs, ys = [table[g][x] for g in logs], [table[g][y] for g in logs]
    out = {"model": y, **summary_json(paired_summary(xs, ys, higher_is_better))}
    w = signed_rank(xs, ys)
    out["rank_biserial"] = _num(w.rank_biserial)
    if test:
        out["wilcoxon"] = signed_rank_json(w)
    if bootstrap:
        out["bootstrap"] = {k: interval_json(v) for k, v in paired_bootstrap(xs, ys, n_boot, seed, level).items()}
    return out


def analysis(table: Table, control: str, heuristics: Sequence[str] = HEURISTICS, *, tests: str = "all",
             higher_is_better: bool = True, alpha: float = 0.05, bootstrap: bool = True, n_boot: int = N_BOOT,
             seed: int = SEED, level: float = LEVEL, nemenyi: bool = False) -> dict:
    """One analysis: ``control`` against each of ``heuristics`` (see the module docstring)."""
    if tests not in TESTS:
        raise ValueError(f"tests must be one of {TESTS}")
    models = (control, *heuristics)
    logs, excluded = complete_blocks(table, models)
    out = {"control": control, "models": list(models), "logs": logs, "excluded_logs": excluded}
    if tests != "none":
        out["friedman"] = (friedman_json(friedman([[table[g][m] for m in models] for g in logs], higher_is_better),
                                         models, alpha if nemenyi else None)
                           if len(logs) >= 2 else None)
    comps = [compare(table, control, h, logs, test=tests == "all", higher_is_better=higher_is_better,
                     bootstrap=bootstrap, n_boot=n_boot, seed=seed, level=level) if logs else
             {"model": h, "n": 0} for h in heuristics]
    if tests == "all" and logs:
        adj = holm({c["model"]: Fraction(c["wilcoxon"]["p_exact"]) for c in comps})
        for c in comps:
            c["p_holm"], c["p_holm_exact"] = _num(adj[c["model"]]), _exact(adj[c["model"]])
            c["reject_holm"] = adj[c["model"]] <= Fraction(str(alpha))
    out["comparisons"] = comps
    return out


def settings(tests: str, higher_is_better: bool, alpha: float, bootstrap: bool, n_boot: int, seed: int,
             level: float) -> dict:
    import numpy
    import scipy

    from .. import __version__
    out = {"tests": tests, "alpha": alpha, "higher_is_better": higher_is_better,
           "differences": "control − heuristic (positive: control higher)",
           "friedman": "chi-squared with tie correction (as scipy.stats.friedmanchisquare), Iman-Davenport F, "
                       "Kendall's W; mean ranks with 1 = best",
           "wilcoxon": "exact signed-rank test over all sign assignments, zeros dropped, midranks for ties, "
                       "two-sided p = min(1, 2 min(P(T+ >= t), P(T+ <= t)))",
           "holm": "step-down adjusted p-values; reject when p_holm <= alpha",
           "effect_size": "matched-pairs rank-biserial correlation (T+ - T-) / (T+ + T-)",
           "versions": {"dfgx": __version__, "scipy": scipy.__version__, "numpy": numpy.__version__}}
    if bootstrap:
        out["bootstrap"] = {"method": METHOD, "n_boot": n_boot, "seed": seed, "level": level}
    return out


def knee_comparisons(table: Table, metric: str, *, controls: Sequence[str] = CONTROLS, heuristics: Sequence[str] = HEURISTICS,
       tests: str = "all", higher_is_better: bool = True, alpha: float = 0.05, bootstrap: bool = True,
       n_boot: int = N_BOOT, seed: int = SEED, level: float = LEVEL, nemenyi: bool = False) -> dict:
    """The analyses for one metric (one per control); with several controls the check with Holm over
    all comparisons, and with two the controls against each other."""
    kw = dict(tests=tests, higher_is_better=higher_is_better, alpha=alpha, bootstrap=bootstrap, n_boot=n_boot,
              seed=seed, level=level)
    models = (*controls, *heuristics)
    out = {"metric": metric, "settings": settings(**kw),
           "data": {g: {m: _num(row.get(m)) for m in models} for g, row in table.items()},
           "analyses": {c: analysis(table, c, heuristics, nemenyi=nemenyi, **kw) for c in controls}}
    if tests == "all" and len(controls) > 1:
        pairs = {(c, h["model"]): h for c in controls for h in out["analyses"][c]["comparisons"] if "wilcoxon" in h}
        adj = holm({key: Fraction(h["wilcoxon"]["p_exact"]) for key, h in pairs.items()})
        rows = [{"control": c, "model": m, "p": h["wilcoxon"]["p"], "p_holm_family": h["p_holm"],
                 "p_holm_all": _num(adj[c, m]), "p_holm_all_exact": _exact(adj[c, m]),
                 "reject_family": h["reject_holm"], "reject_all": adj[c, m] <= Fraction(str(alpha))}
                for (c, m), h in pairs.items()]
        out["holm_all"] = {"m": len(rows), "comparisons": rows,
                           "conclusions_unchanged": all(r["reject_family"] == r["reject_all"] for r in rows)}
    if len(controls) == 2:
        a, b = controls
        logs, excluded = complete_blocks(table, (a, b))
        cmp = compare(table, a, b, logs, test=False, higher_is_better=higher_is_better, bootstrap=bootstrap,
                      n_boot=n_boot, seed=seed, level=level) if logs else {"model": b, "n": 0}
        out["between_controls"] = {"control": a, "logs": logs, "excluded_logs": excluded, **cmp}
    return out


def write_json(result: dict, path: str | os.PathLike) -> Path:
    """Write ``result`` atomically (UTF-8, indented, no NaN)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path
