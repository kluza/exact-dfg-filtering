"""Knee windows and the end of the front (dfgx.frontier.windows)."""
import pytest

from dfgx.frontier import WINDOWS, FrontInfo, k_front, k_max, k_max_wide, knee, window_end


@pytest.mark.parametrize("call", [
    lambda: k_max(1, 1, 5), lambda: k_max(10, 0, 5), lambda: k_max(10, 6, 5),
    lambda: k_max(10.0, 2, 5), lambda: k_max(True, 2, 5), lambda: k_max_wide(5, 9, 20),
    lambda: k_front(10, 9, 20, 12.0),
])
def test_invalid_arguments(call):
    with pytest.raises((TypeError, ValueError)):
        call()


def windows(V, k_min, E):
    return {"main": k_max(V, k_min, E), "wide": k_max_wide(V, k_min, E)}


def test_windows():
    # the small DFG of conftest.py: |V| = 6, k_min = 5, |E| = 7
    assert k_max(6, 5, 7) == 7                           # max(9, 10) capped by |E|
    assert windows(13, 12, 77) == {"main": 19, "wide": 24}       # Road Traffic
    assert windows(12, 16, 25) == {"main": 21, "wide": 22}       # UTI: k_min + 5
    assert windows(31, 30, 146) == {"main": 46, "wide": 60}      # CCC: 1.5 |V|
    assert windows(18, 18, 130) == {"main": 27, "wide": 34}      # Sepsis
    assert k_max(50, 1, 40) == 40 and k_max_wide(50, 1, 40) == 40    # capped by |E|


def test_k_front():
    assert k_front(43, 42, 592, 72) == 84                # BPIC 2018: the wide window
    assert k_front(43, 42, 592, 90) == 90                # a heuristic beyond both windows
    assert k_front(31, 30, 146, 39) == 60                # CCC: the wide window
    assert k_front(12, 16, 25, 17) == 22                 # UTI
    assert k_front(12, 16, 20, 17) == 20                 # capped by |E|


def test_front_info_windows_and_knees():
    # |V| = 6, k_min = 5, |E| = 12: main window to max(9, 10) = 10, wide window to 2 (|V| - 1) = 10
    f = FrontInfo("x", 6, 12, 100, tuple(range(5, 13)), (40, 70, 85, 90, 93, 95, 96, 97))
    assert set(WINDOWS) == {"main", "wide"} and f.k_min == 5
    assert (window_end(f, "main"), window_end(f, "wide")) == (10, 10)
    assert knee(f) == knee(f, "wide") == 7               # largest W~ - k~ above the chord
    short = FrontInfo("y", 6, 12, 100, (5, 6, 7), (40, 70, 85))
    with pytest.raises(ValueError, match="ends at 10"):
        knee(short)
    assert knee(FrontInfo("z", 3, 3, 10, (2, 3), (5, 10))) is None      # two budgets: no knee
