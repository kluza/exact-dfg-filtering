"""Input files of the figures and their consistency checks.

One directory:

* ``datasets.csv``: ``dataset,label,n_vertices,k_min,k_star,k_max,W_full`` and optionally
  ``group`` (``synthetic`` or ``real``; missing: ``real``) and ``k_star4,k_max4``; ``k_star`` and
  ``k_max`` are the knee and the end of the main knee window, ``k_star4`` and ``k_max4`` those of
  the wide window (empty: no knee);
* ``models.csv``: ``dataset,model,k,W,fitness,p_ent`` with model in G, TWE+G, SMf+G, TWE,
  SMf, OPT_min, OPT_knee, OPT_knee4; for the OPT models optionally ``n_opt`` and the ranges
  ``fitness_lo, fitness_hi, p_ent_lo, p_ent_hi`` over the optima found (at most ten per budget);
  OPT values are those of the canonical optimum;
* ``equal_budget.csv``: ``dataset,family,k,n_opt,fit_opt,fit_opt_lo,fit_opt_hi,pent_opt,
  pent_opt_lo,pent_opt_hi``: the exact model at the budget of each heuristic family;
  ``*_opt`` is the canonical optimum, ``*_lo/_hi`` the range over the
  optima found;
* ``pareto/<dataset>.csv``: ``k,W`` (certified front).

Empty cells mean "not computed"; the figures say what is missing instead of skipping it. The
synthetic examples of [1] have fronts and model sizes but no logs, so the quality figures use
:func:`quality` (real-life logs only) and the fronts use every dataset.

:func:`check` returns errors (inputs that contradict each other: an OPT model whose k is not
its budget (k_min, k*, k*_4) or whose W is not W*(k), an equal-budget k that is not the
heuristic's k) and warnings (a heuristic above the front, a heuristic of a real-life log
without its equal-budget row). The figures stop on errors; ``strict`` (the verify gate) also on warnings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .style import FAMILIES

OPT_BUDGET = {"OPT_min": "k_min", "OPT_knee": "k_star", "OPT_knee4": "k_star4"}


class InputError(ValueError):
    pass


@dataclass
class Inputs:
    datasets: object                  # pandas DataFrame, ordered by |V|
    models: object
    equal_budget: object | None
    fronts: dict = field(default_factory=dict)       # dataset -> DataFrame k, W


GROUPS = ("synthetic", "real")      # order of the groups in the figures


def load(data_dir: str | Path) -> Inputs:
    import pandas as pd

    d = Path(data_dir)
    ds = pd.read_csv(d / "datasets.csv")
    if "group" not in ds:
        ds["group"] = "real"
    ds["_g"] = ds["group"].map(GROUPS.index)
    ds = ds.sort_values(["_g", "n_vertices", "dataset"]).drop(columns="_g").reset_index(drop=True)
    models = pd.read_csv(d / "models.csv")
    eqb = pd.read_csv(d / "equal_budget.csv") if (d / "equal_budget.csv").exists() else None
    fronts = {}
    for name in ds["dataset"]:
        p = d / "pareto" / f"{name}.csv"
        if p.exists():
            fronts[name] = pd.read_csv(p).sort_values("k").reset_index(drop=True)
    return Inputs(ds, models, eqb, fronts)


def quality(inp: Inputs) -> Inputs:
    """The real-life logs only (the quality figures; the synthetic examples have no logs)."""
    real = set(inp.datasets[inp.datasets["group"] == "real"]["dataset"])
    eqb = inp.equal_budget[inp.equal_budget["dataset"].isin(real)] if inp.equal_budget is not None else None
    return Inputs(inp.datasets[inp.datasets["dataset"].isin(real)].reset_index(drop=True),
                  inp.models[inp.models["dataset"].isin(real)].reset_index(drop=True),
                  eqb, {k: v for k, v in inp.fronts.items() if k in real})


def check(inp: Inputs) -> tuple[list[str], list[str]]:
    """(errors, warnings) of the inputs; see the module docstring."""
    errors, warnings = [], []
    ds = inp.datasets.set_index("dataset")
    unknown = sorted(set(inp.models["dataset"]) - set(ds.index))
    if unknown:
        errors.append(f"models.csv has datasets missing from datasets.csv: {unknown}")
    for _, m in inp.models.iterrows():
        if m["dataset"] not in ds.index:
            continue
        r = ds.loc[m["dataset"]]
        front = inp.fronts.get(m["dataset"])
        Wstar = dict(zip(front["k"], front["W"])) if front is not None else {}
        if m["model"] in OPT_BUDGET:
            want = int(r[OPT_BUDGET[m["model"]]])
            if int(m["k"]) != want:
                errors.append(f"{m['dataset']} {m['model']}: k = {int(m['k'])}, but "
                              f"{OPT_BUDGET[m['model']]} = {want} in datasets.csv")
            if int(m["k"]) in Wstar and int(m["W"]) != int(Wstar[int(m["k"])]):
                errors.append(f"{m['dataset']} {m['model']}: W = {int(m['W'])} is not W*({int(m['k'])}) = "
                              f"{int(Wstar[int(m['k'])])}")
        elif m["model"] in FAMILIES:
            if int(m["k"]) in Wstar and int(m["W"]) > int(Wstar[int(m["k"])]):
                warnings.append(f"{m['dataset']} {m['model']}: W = {int(m['W'])} above the front "
                                f"W*({int(m['k'])}) = {int(Wstar[int(m['k'])])}")
    if inp.equal_budget is not None:
        real = set(ds[ds["group"] == "real"].index) if "group" in ds else set(ds.index)
        heur = inp.models[inp.models["model"].isin(FAMILIES) & inp.models["dataset"].isin(real)]
        have = {(d, f): int(k) for d, f, k in inp.equal_budget[["dataset", "family", "k"]].itertuples(index=False)}
        for _, h in heur.iterrows():
            key = (h["dataset"], h["model"])
            if key not in have:
                warnings.append(f"{h['dataset']} {h['model']}: no equal-budget row")
            elif have[key] != int(h["k"]):
                errors.append(f"{h['dataset']} {h['model']}: equal-budget k = {have[key]}, heuristic k = {int(h['k'])}")
    return errors, warnings


def load_checked(data_dir: str | Path, strict: bool = False, report=print) -> Inputs:
    """:func:`load` and :func:`check`; raise :class:`InputError` on errors (and warnings if strict)."""
    inp = load(data_dir)
    errors, warnings = check(inp)
    for w in warnings:
        report(f"warning: {w}")
    if errors or (strict and warnings):
        raise InputError("; ".join(errors + (warnings if strict else [])))
    return inp
