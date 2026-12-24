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
from ..latex import row, table
from .common import REF1, dataset_fields, grouped_body, label

FILE = "table_optima_comparison"
LABEL = "tab:mwm_dfg_comparison"
CAP = 10        # the cap of ExactModel.enumerate_optima: an incomplete count of CAP means more than CAP optima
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


def _optima_prefix(complete: bool, value: int) -> str:
    """Prefix of the number of optima: none for an exact count; ``$>$`` when the enumeration stopped at one more
    optimum than CAP; ``$\\geq$`` when it stopped earlier (time limit), so the count is a lower bound."""
    return "" if complete else (r"$>$\," if value >= CAP else r"$\geq$\,")


def _row(c: Cells, i: int) -> str:
    p = f"rows/{i}"
    sizes = [c.num(f"{p}/sizes/{h}", "integer") for h in HEURISTICS]
    optima = c.num(f"{p}/optima/value", "integer",
                   prefix=_optima_prefix(c.get(f"{p}/optima/complete"), c.get(f"{p}/optima/value")))
    return row([label(c, f"{p}/label"), c.num(f"{p}/n_vertices", "integer"), c.num(f"{p}/n_edges", "integer"),
                *sizes, c.num(f"{p}/k_min", "integer"), c.num(f"{p}/w_star", "integer"), optima,
                c.num(f"{p}/gap", "signed"), c.num(f"{p}/gap_rel", "percent", places=0)])


def render(c: Cells) -> str:
    header = [r"\multirow{2}{*}{Dataset} & \multicolumn{2}{c}{Full DFG} & "
              r"\multicolumn{5}{c}{Heuristics " + REF1 + r" ($|E|$)} & "
              r"\multicolumn{3}{c}{Minimum sound DFG (MILP)} & \multirow{2}{*}{$\Delta E$} & "
              r"\multirow{2}{*}{$\Delta E / k_{\min}$} \\",
              r"\cmidrule(lr){2-3} \cmidrule(lr){4-8} \cmidrule(lr){9-11}",
              r" & $|V|$ & $|E|$ & G & TWE & TWE+G & SMf & SMf+G & "
              r"$k_{\min}$ & $W^*(k_{\min})$ & Optima & & \\"]
    time_limited = any(not r["optima"]["complete"] and r["optima"]["value"] < CAP for r in c.get("rows"))
    caption = (r"Sizes of the heuristic DFGs " + REF1 + r" and of the minimum sound DFG; $|E|$ without "
               r"self-loops; every edge is counted once. Optima: number of minimum sound DFGs ($>$: more than ten "
               r"optima; enumeration stopped)." + (r" $\geq$: lower bound, time limit reached." if time_limited else "")
               + r" $\Delta E$: excess size of the smallest heuristic DFG (its number of edges minus $k_{\min}$).")
    return table(FILE, LABEL, caption, "lrrrrrrrrrrrr", header, grouped_body(c, 13, _row), wide=True)
