"""The two knee windows of a front, the last budget of the front, and the knee (Kneedle) in each window.

A window runs from ``k_min`` to an end that depends on |V|, k_min and |E|:

* ``main`` (:func:`k_max`): min(|E|, max(⌊1.5|V|⌋, k_min + 5)), the sparse DFGs (mean degree at most 3);
* ``wide`` (:func:`k_max_wide`): min(|E|, 2(|V| − 1)), which contains every inclusion-minimal sound DFG.

All arithmetic is on integers. Notation: ``V`` is the number of vertices of the DFG including the
two terminals (|V|), ``E`` the number of edges without self-loops, ``k_min`` the smallest size of
a sound spanning sub-DFG, ``h_max`` the largest heuristic model (distinct edges).
:class:`FrontInfo` is what the knee of one log needs: its sizes and the front W*(k) from
``k_min`` on.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .knee import kneedle


def _ints(**values: int) -> None:
    for name, value in values.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an int, got {value!r}")


def _check(V: int, k_min: int, E: int) -> None:
    _ints(V=V, k_min=k_min, E=E)
    if V < 2:
        raise ValueError("a DFG has at least the two terminals (V >= 2)")
    if not 1 <= k_min <= E:
        raise ValueError(f"need 1 <= k_min <= E, got k_min={k_min}, E={E}")


def k_max(V: int, k_min: int, E: int) -> int:
    """Main window: ``min(E, max(floor(1.5 V), k_min + 5))``.

    ``floor(1.5 V)``: the largest edge count with mean degree (in + out) ``2 E / V`` at most 3;
    single activities may have a higher degree;
    ``k_min + 5``: at least 6 budgets in the window; ``E``: the front ends at ``k = E``.
    """
    _check(V, k_min, E)
    return min(E, max(3 * V // 2, k_min + 5))


def k_max_wide(V: int, k_min: int, E: int) -> int:
    """Wide window (the window of the second knee DFG): ``min(E, 2 (V - 1))``.

    An inclusion-minimal sound DFG is the union of a spanning out-arborescence from the start
    and a spanning in-arborescence into the end (otherwise an edge could be removed), so it has
    at most ``2 (V - 1)`` edges; in particular ``k_min <= 2 (V - 1)``. TWE and SMf build such a
    union, so their DFGs have at most ``2 (V - 1)`` edges too. The mean degree ``2 E / V`` stays
    below 4.
    """
    _check(V, k_min, E)
    if k_min > 2 * (V - 1):
        raise ValueError(f"k_min={k_min} exceeds 2(V-1)={2 * (V - 1)}: not the k_min of a DFG with V={V}")
    return min(E, 2 * (V - 1))


def k_front(V: int, k_min: int, E: int, h_max: int) -> int:
    """Last budget of the front: ``min(E, max(k_max, k_max_wide, h_max))``.

    The front covers both knee windows and reaches the largest heuristic model, because the
    equal-budget comparisons need ``W*(k_H)``.
    """
    _check(V, k_min, E)
    _ints(h_max=h_max)
    return min(E, max(k_max(V, k_min, E), k_max_wide(V, k_min, E), h_max))


WindowFn = Callable[[int, int, int], int]

WINDOWS: dict[str, WindowFn] = {"main": k_max, "wide": k_max_wide}


@dataclass(frozen=True)
class FrontInfo:
    """Sizes of a DFG and its front W*(k) on consecutive budgets from k_min."""
    name: str
    V: int
    E: int
    w_full: int
    ks: tuple[int, ...]
    Ws: tuple[int, ...]

    @property
    def k_min(self) -> int:
        return self.ks[0]


def window_end(front: FrontInfo, window: str) -> int:
    return WINDOWS[window](front.V, front.k_min, front.E)


def knee(front: FrontInfo, window: str = "main") -> int | None:
    """Knee of ``front`` in ``window`` (simplified Kneedle); ``None``: the window has no knee."""
    k_end = window_end(front, window)
    if k_end > front.ks[-1]:
        raise ValueError(f"{front.name}: window {window} ends at {k_end}, the front at {front.ks[-1]}")
    n = k_end - front.k_min + 1
    return kneedle(front.ks[:n], front.Ws[:n])
