"""Knee detectors (dfgx.frontier.knee) on synthetic fronts with a known knee."""
import random

import pytest

from dfgx.frontier import (
    DETECTORS,
    concavity_violations,
    knee_bisection,
    kneedle,
    kneedle_s,
    l_method,
    marginal_gain,
    max_curvature,
    mean_gain_rule,
)


def piecewise(k0, knee, k1, steep, flat, w0=100):
    """Concave front: gain `steep` per edge up to `knee`, then `flat`."""
    ks = list(range(k0, k1 + 1))
    Ws, w = [], w0
    for k in ks:
        if k > k0:
            w += steep if k <= knee else flat
        Ws.append(w)
    return ks, Ws


KS, WS = piecewise(10, 15, 30, steep=10, flat=1)     # knee at k = 15


@pytest.mark.parametrize("detector", ["kneedle", "kneedle_s", "l_method", "max_curvature"])
def test_detectors_find_a_sharp_knee(detector):
    assert DETECTORS[detector](KS, WS) == 15


def test_marginal_gain_on_a_sharp_knee():
    # gains: 10 then 1 per edge; with W_full = 200 that is 5 % then 0.5 %
    assert marginal_gain(KS, WS, w_full=200, threshold_pct=2) == 15
    assert marginal_gain(KS, WS, w_full=200, threshold_pct="0.4") is None   # never below 0.4 %
    assert marginal_gain(KS, WS, w_full=200, threshold_pct=6) == 10


def test_no_knee_on_a_straight_or_convex_front():
    ks = list(range(5, 15))
    line = [3 * k for k in ks]
    convex = [k * k for k in ks]
    for Ws in (line, convex):
        assert kneedle(ks, Ws) is None and kneedle_s(ks, Ws) is None
    # the mean-gain rule describes Kneedle only on concave fronts
    assert mean_gain_rule(ks, line) is None and mean_gain_rule(ks, convex) == 14
    assert marginal_gain(ks, line, w_full=100) is None                     # 3 % per edge throughout


@pytest.mark.parametrize("detector", sorted(DETECTORS))
def test_fewer_than_three_points_give_no_knee(detector):
    extra = {"w_full": 100} if detector == "marginal_gain" else {}
    for ks, Ws in (([5], [10]), ([5, 6], [10, 12])):
        assert DETECTORS[detector](ks, Ws, **extra) is None


def test_l_method_needs_four_points():
    assert l_method([1, 2, 3], [1, 5, 6]) is None
    assert l_method([1, 2, 3, 4], [1, 5, 6, 7]) == 2


def test_flat_window_has_no_knee():
    assert kneedle([1, 2, 3], [5, 5, 5]) is None


def test_ties_go_to_the_smallest_budget():
    # difference curve 0, 1/3, 1/3, 0 (exactly): two maxima at k = 1 and 2
    ks, Ws = [0, 1, 2, 3], [0, 4, 6, 6]
    d = [w / 6 - k / 3 for k, w in zip(ks, Ws)]
    assert d[1] == pytest.approx(d[2])
    assert kneedle(ks, Ws) == 1


def test_malformed_input():
    with pytest.raises(ValueError):
        kneedle([1, 3, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        kneedle([1, 2, 3], [3, 2, 4])
    with pytest.raises(ValueError):
        kneedle([1, 2], [1, 2, 3])


def test_kneedle_s_sensitivity():
    assert kneedle_s(KS, WS, S="0.5") == kneedle_s(KS, WS, S=1) == kneedle_s(KS, WS, S=2) == 15
    # a large S asks for a drop the curve never makes
    assert kneedle_s(KS, WS, S=100) is None


def test_kneedle_s_takes_the_first_qualifying_local_maximum():
    # two bends: steep to k=5, medium to k=12, flat after; the first bend is a knee for S = 1
    ks = list(range(31))
    Ws, w = [], 0
    for k in ks:
        if k:
            w += 20 if k <= 5 else (6 if k <= 12 else 1)
        Ws.append(w)
    assert kneedle(ks, Ws) in (5, 12)
    assert kneedle_s(ks, Ws, S=1) in (5, 12)


def concave_front(rng, n):
    gains = sorted((rng.randint(1, 50) for _ in range(n - 1)), reverse=True)
    Ws = [rng.randint(0, 100)]
    for g in gains:
        Ws.append(Ws[-1] + g)
    k0 = rng.randint(1, 50)
    return list(range(k0, k0 + n)), Ws


@pytest.mark.parametrize("seed", range(40))
def test_kneedle_equals_the_mean_gain_rule_on_concave_fronts(seed):
    rng = random.Random(seed)
    ks, Ws = concave_front(rng, rng.randint(3, 40))
    assert kneedle(ks, Ws) == mean_gain_rule(ks, Ws)


def test_gain_equal_to_the_mean():
    # gains 4, 2, 0, mean 2: the difference above the chord is the same at k = 1 and k = 2;
    # kneedle takes the smaller budget, the last one whose gain exceeds the mean
    ks, Ws = [0, 1, 2, 3], [0, 4, 6, 6]
    assert (kneedle(ks, Ws), mean_gain_rule(ks, Ws)) == (1, 1)
    ks, Ws = [0, 1, 2, 3, 4], [0, 6, 9, 12, 12]           # gains 6, 3, 3, 0: mean 3
    assert (kneedle(ks, Ws), mean_gain_rule(ks, Ws)) == (1, 1)


def test_max_curvature_is_interior():
    ks, Ws = piecewise(0, 2, 12, steep=50, flat=1)
    assert max_curvature(ks, Ws) == 2
    ks, Ws = piecewise(0, 1, 12, steep=50, flat=1)     # bend at the first interior point
    assert max_curvature(ks, Ws) == 1


def test_l_method_with_noise():
    ks, Ws = piecewise(10, 15, 30, steep=10, flat=1)
    Ws = [w + (1 if k % 3 == 0 else 0) for k, w in zip(ks, Ws)]
    assert l_method(ks, Ws) in (14, 15, 16)


def test_concavity_violations():
    assert concavity_violations(KS, WS) == []
    assert concavity_violations([1, 2, 3, 4, 5], [0, 5, 7, 10, 11]) == [4]      # gains 5, 2, 3, 1
    assert concavity_violations([1, 2], [0, 5]) == []


# --- knee_bisection -------------------------------------------------------------------------
def _concave(rng, n, k0=20):
    """A random concave front with n budgets (gains non-increasing, some ties)."""
    gains = sorted((rng.choice([0, 1, 1, 2, 3, 5, 8, 13, 40, 100]) for _ in range(n - 1)), reverse=True)
    ws = [1000]
    for g in gains:
        ws.append(ws[-1] + g)
    return list(range(k0, k0 + n)), ws


def test_bisection_equals_kneedle_on_concave_fronts():
    rng = random.Random(7)
    for _ in range(2000):
        n = rng.randint(1, 120)
        ks, ws = _concave(rng, n)
        front = dict(zip(ks, ws))
        calls = []

        def w(k, calls=calls, front=front):
            calls.append(k)
            return front[k]
        k, used = knee_bisection(w, ks[0], ks[-1])
        assert k == kneedle(ks, ws)
        assert len(calls) == len(set(calls)) == len(used)          # each budget at most once
        if n >= 3:
            assert {ks[0], ks[-1]} <= set(used)
            assert len(used) <= 2 + 2 * (n - 1).bit_length()


def test_bisection_needs_few_values_on_a_long_window():
    ks, ws = piecewise(100, 160, 500, steep=50, flat=1)
    front = dict(zip(ks, ws))
    k, used = knee_bisection(front.__getitem__, 100, 500)
    assert k == kneedle(ks, ws) == 160
    assert len(used) <= 20 < len(ks)


def test_bisection_without_a_knee():
    ks = list(range(5, 15))
    assert knee_bisection(lambda k: 3 * k, 5, 14)[0] is None            # straight front
    assert knee_bisection(lambda k: 7, 5, 14)[0] is None                # flat front
    assert knee_bisection(lambda k: k, 5, 6) == (None, [])              # fewer than 3 budgets
    with pytest.raises(ValueError):
        knee_bisection(lambda k: -k, 5, 14)
    assert ks                                                           # (window of the first cases)


def _front(gains):
    ws = [0]
    for g in gains:
        ws.append(ws[-1] + g)
    return list(range(len(ws))), ws


def test_bisection_on_fronts_that_are_not_concave():
    # one rise after a dip that the bisection meets on its way: same knee as kneedle
    ks, ws = _front([10, 1, 1, 9, 1, 1, 1, 1])
    assert concavity_violations(ks, ws) == [4]
    assert knee_bisection(dict(zip(ks, ws)).__getitem__, 0, 8)[0] == kneedle(ks, ws) == 4
    # a rise the bisection steps over: it returns the end of the first run (k = 1), kneedle the
    # largest difference above the chord (k = 4)
    ks, ws = _front([10, 1, 1, 9, 1, 1, 1, 1, 1, 1])
    assert kneedle(ks, ws) == 4
    assert knee_bisection(dict(zip(ks, ws)).__getitem__, 0, 10)[0] == 1
