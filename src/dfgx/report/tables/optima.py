"""Minimum table (``tab:mwm_dfg_comparison``): heuristic model sizes against the minimum sound DFG.

Per dataset: |V| and |E| (without self-loops), the sizes of G, TWE, TWE+G, SMf and SMf+G
(distinct edges; the TWE files of [1] repeat some edge lines, see ``stages.common.distinct``),
k_min and W*(k_min), the number of optima at k_min (exact when the enumeration finished,
otherwise the number listed, a lower bound written "≥"), the gap ΔE = smallest heuristic −
k_min and its relative size ΔE/k_min. Heuristic sizes equal to k_min are bold. The solve
times are in the runtime table.

Inputs of :func:`data` (per dataset key): ``facts`` (``n_vertices``, ``n_edges``),
``heuristics`` (sizes by algorithm), ``kmin`` (``k_min``, ``w_star``, ``n_optima``,
``optima_complete``).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Mapping

from ..cells import Cells
from ..datasets import ordered
from ..latex import bold, row, table
from .common import REF1, dataset_fields, grouped_body, label

FILE = "table_optima_comparison"
LABEL = "tab:mwm_dfg_comparison"
HEURISTICS = ("G", "TWE", "TWE+G", "SMf", "SMf+G")


def _bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    raise ValueError(f"not a boolean: {v!r}")


def optima_count(info: Mapping) -> dict:
    """``{"value": n, "complete": bool}``; an incomplete count is a lower bound."""
    return {"value": int(info["n_optima"]), "complete": _bool(info["optima_complete"])}


def data(facts: Mapping, heuristics: Mapping, kmin: Mapping) -> dict:
    rows = []
    for key in ordered(kmin):
        sizes = {h: int(heuristics[key][h]) for h in HEURISTICS}
        k = int(kmin[key]["k_min"])
        if min(sizes.values()) < k:
            raise ValueError(f"{key}: a heuristic model is smaller than k_min")
        gap = min(sizes.values()) - k
        rows.append({**dataset_fields(key), "n_vertices": int(facts[key]["n_vertices"]),
                     "n_edges": int(facts[key]["n_edges"]), "sizes": sizes, "k_min": k,
                     "w_star": int(kmin[key]["w_star"]), "optima": optima_count(kmin[key]),
                     "gap": gap, "gap_rel": Fraction(gap, k)})
    return {"rows": rows}


def _row(c: Cells, i: int) -> str:
    p = f"rows/{i}"
    k = c.get(f"{p}/k_min")
    sizes = [bold(c.num(f"{p}/sizes/{h}", "integer"), c.get(f"{p}/sizes/{h}") == k) for h in HEURISTICS]
    complete = c.get(f"{p}/optima/complete")
    optima = c.num(f"{p}/optima/value", "integer", prefix="" if complete else r"$\geq$\,")
    return row([label(c, f"{p}/label"), c.num(f"{p}/n_vertices", "integer"), c.num(f"{p}/n_edges", "integer"),
                *sizes, bold(c.num(f"{p}/k_min", "integer")), c.num(f"{p}/w_star", "integer"), optima,
                c.num(f"{p}/gap", "signed"), c.num(f"{p}/gap_rel", "percent", places=0)])


def render(c: Cells) -> str:
    header = [r"\multirow{2}{*}{\textbf{Dataset}} & \multicolumn{2}{c}{\textbf{Full DFG}} & "
              r"\multicolumn{5}{c}{\textbf{Heuristics} " + REF1 + r" ($|E|$)} & "
              r"\multicolumn{3}{c}{\textbf{Minimum sound DFG (MILP)}} & \multirow{2}{*}{$\Delta E$} & "
              r"\multirow{2}{*}{$\Delta E / k_{\min}$} \\",
              r"\cmidrule(lr){2-3} \cmidrule(lr){4-8} \cmidrule(lr){9-11}",
              r" & $|V|$ & $|E|$ & \textbf{G} & \textbf{TWE} & \textbf{TWE+G} & \textbf{SMf} & \textbf{SMf+G} & "
              r"$k_{\min}$ & $W^*(k_{\min})$ & \textbf{Optima} & & \\"]
    caption = (r"Sizes of the heuristic DFGs " + REF1 + r" and of the minimum sound DFG. $|E|$ without "
               r"self-loops; every edge is counted once. Bold: $k_{\min}$ and the heuristic DFGs that reach it. "
               r"\textbf{Optima}: number of sound DFGs with $k_{\min}$ edges and weight $W^*(k_{\min})$ "
               r"($\geq$: lower bound, the enumeration was stopped). $\Delta E$: smallest heuristic DFG minus "
               r"$k_{\min}$.")
    return table(FILE, LABEL, caption, "lrrrrrrrrrrrr", header, grouped_body(c, 13, _row), wide=True)
