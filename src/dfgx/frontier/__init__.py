"""The exact front W*(k) and its knee."""
from __future__ import annotations

from dataclasses import dataclass

from .front import (
    FORMAT,
    Front,
    FrontCacheError,
    FrontError,
    FrontPoint,
    compute_front,
    front_header,
    read_cache,
    validate,
)
from .knee import (
    DETECTORS,
    MIN_POINTS,
    concavity_violations,
    knee_bisection,
    kneedle,
    kneedle_s,
    l_method,
    marginal_gain,
    max_curvature,
    mean_gain_rule,
)
from .windows import WINDOWS, FrontInfo, k_front, k_max, k_max_wide, knee, window_end


@dataclass(frozen=True)
class Knee:
    window: str
    k_max: int
    detector: str
    k_star: int | None          # None: no knee in this window
    n_points: int


def knee_in_window(front: Front, k_max: int, detector: str = "kneedle", **params) -> int | None:
    """Knee of ``front`` on [k_min, k_max] with one of :data:`~dfgx.frontier.knee.DETECTORS`."""
    ks, Ws = front.window(k_max)
    if detector == "marginal_gain":
        params.setdefault("w_full", front.w_full)
    return DETECTORS[detector](ks, Ws, **params)


def knees(front: Front, windows: dict[str, int], detectors: tuple[str, ...] = ("kneedle",)) -> list[Knee]:
    """Knees for every window (name -> k_max) and detector, all from the same front."""
    out = []
    for name, end in windows.items():
        n = len(front.window(end)[0])
        for det in detectors:
            out.append(Knee(name, end, det, knee_in_window(front, end, det), n))
    return out


__all__ = [
    "DETECTORS",
    "FORMAT",
    "MIN_POINTS",
    "Front",
    "FrontInfo",
    "WINDOWS",
    "FrontCacheError",
    "FrontError",
    "FrontPoint",
    "Knee",
    "compute_front",
    "concavity_violations",
    "front_header",
    "knee",
    "knee_bisection",
    "knee_in_window",
    "kneedle",
    "kneedle_s",
    "knees",
    "l_method",
    "marginal_gain",
    "max_curvature",
    "mean_gain_rule",
    "read_cache",
    "validate",
    "window_end",
    "k_front",
    "k_max",
    "k_max_wide",
]
