"""The certified front and its cache file (dfgx.frontier.front)."""
import json

import pytest

from dfgx.exact import ExactModel
from dfgx.frontier import (FORMAT, Front, FrontCacheError, FrontError, FrontPoint, compute_front, front_header,
                           knee_in_window, knees, read_cache, validate)
from dfgx.io.tgf import read_tgf
from dfgx.provenance import hardware, package_hash


@pytest.fixture(scope="module")
def example(small_dfg):
    return ExactModel(small_dfg)


@pytest.fixture(scope="module")
def sepsis(repo_root):
    dfg, _ = read_tgf(repo_root / "data/dfgs/real-life/Sepsis-Cases-Event-Log-full.tgf")
    return ExactModel(dfg)


def test_front_of_the_small_dfg(example):
    f = compute_front(example, 7)
    assert (f.k_min, f.k_to, f.ks, f.Ws) == (5, 7, (5, 6, 7), (20, 23, 26))
    assert [p.source for p in f.points] == ["kmin_lexico", "fixed_k", "fixed_k"]
    assert all(p.certified for p in f.points)
    assert f.W(6) == 23 and f.w_full == 26 and f.coverage(7) == 1
    with pytest.raises(KeyError):
        f.W(8)
    assert f.window(6) == ((5, 6), (20, 23))
    with pytest.raises(FrontError):
        f.window(8)


def test_k_to_is_capped_and_checked(example):
    assert compute_front(example, 100).k_to == 7
    with pytest.raises(FrontError):
        compute_front(example, 4)


def test_header(example):
    h = front_header(example)
    assert h["format"] == FORMAT and (h["n_vertices"], h["n_edges"], h["w_full"], h["min_weight"]) == (6, 7, 26, 1)
    assert h["solver"]["threads"] == 1 and h["solver"]["mip_rel_gap"] == 0.0 and h["solver"]["tighten"] is True
    assert len(h["model_hash"]) == 64 and h["highs_version"].count(".") == 2
    # the solve times of the points belong to the code of the exact model and to the machine
    assert h["exact_code"] == package_hash("exact") and h["machine"] == hardware()


def count_solves(model, monkeypatch):
    calls = []
    for name in ("kmin_lexico", "fixed_k"):
        original = getattr(model, name)

        def wrapped(*args, _orig=original, _name=name, **kwargs):
            calls.append((_name, args))
            return _orig(*args, **kwargs)
        monkeypatch.setattr(model, name, wrapped)
    return calls


def test_cache_is_reused_and_extended(sepsis, tmp_path, monkeypatch):
    cache = tmp_path / "fronts" / "sepsis.jsonl"
    calls = count_solves(sepsis, monkeypatch)
    f1 = compute_front(sepsis, 21, cache=cache)
    assert [c[0] for c in calls] == ["kmin_lexico", "fixed_k", "fixed_k", "fixed_k"]
    lines = cache.read_text().splitlines()
    assert len(lines) == 5 and json.loads(lines[0]) == front_header(sepsis)
    calls.clear()
    f2 = compute_front(sepsis, 21, cache=cache)              # all points from the file
    assert calls == [] and f2 == f1
    f3 = compute_front(sepsis, 23, cache=cache)              # two new points only
    assert calls == [("fixed_k", (22,)), ("fixed_k", (23,))]
    assert f3.Ws[:4] == f1.Ws and f3.Ws[-2:] == (9240, 9790)
    assert compute_front(sepsis, 20, cache=cache).k_to == 20  # a shorter front from a longer cache


def test_progress_callback(example):
    seen = []
    compute_front(example, 7, progress=seen.append)
    assert [p.k for p in seen] == [5, 6, 7] and all(isinstance(p, FrontPoint) for p in seen)


def write_cache(path, header, points):
    path.write_text("\n".join([json.dumps(header)] + [json.dumps(p) for p in points]) + "\n")


def cached_points(example, tmp_path):
    cache = tmp_path / "ex.jsonl"
    compute_front(example, 7, cache=cache)
    lines = cache.read_text().splitlines()
    return cache, json.loads(lines[0]), [json.loads(x) for x in lines[1:]]


@pytest.mark.parametrize("field, value", [("highs_version", "0.0.0"), ("dfgx_version", "0.0.1"),
                                          ("model_hash", "0" * 64), ("w_full", 27),
                                          ("exact_code", "0" * 64), ("machine", "another")])
def test_cache_with_another_header_is_refused(example, tmp_path, field, value):
    cache, header, points = cached_points(example, tmp_path)
    write_cache(cache, dict(header, **{field: value}), points)
    with pytest.raises(FrontCacheError, match=field):
        compute_front(example, 7, cache=cache)


def test_cache_of_another_model_or_solver_setting_is_refused(example, sepsis, tmp_path, small_dfg):
    cache, _, _ = cached_points(example, tmp_path)
    with pytest.raises(FrontCacheError, match="model_hash"):
        compute_front(sepsis, 20, cache=cache)
    with pytest.raises(FrontCacheError, match="solver"):
        compute_front(ExactModel(small_dfg, tighten=False), 7, cache=cache)


@pytest.mark.parametrize("damage", ["uncertified", "gap", "duplicate", "decreasing", "garbage", "first_not_lexico"])
def test_damaged_cache_is_refused(example, tmp_path, damage):
    cache, header, points = cached_points(example, tmp_path)
    if damage == "uncertified":
        points[1]["certified"] = False
    elif damage == "gap":
        del points[1]
    elif damage == "duplicate":
        points.append(dict(points[1]))
    elif damage == "decreasing":
        points[2]["W"] = 22
    elif damage == "first_not_lexico":
        points[0]["source"] = "fixed_k"
    if damage == "garbage":
        cache.write_text(cache.read_text() + "{not json\n")
    else:
        write_cache(cache, header, points)
    with pytest.raises(FrontCacheError):
        compute_front(example, 7, cache=cache)


def test_cache_with_only_a_header_is_completed(example, tmp_path):
    cache = tmp_path / "ex.jsonl"
    cache.write_text(json.dumps(front_header(example)) + "\n")
    assert compute_front(example, 7, cache=cache).Ws == (20, 23, 26)
    assert len(read_cache(cache, front_header(example))) == 3


def test_validate_zero_weights_allow_flat_steps(example):
    header = dict(front_header(example), min_weight=0)
    pts = [FrontPoint(5, 20, "kmin_lexico", 0.0, True, 0, 0, 0), FrontPoint(6, 20, "fixed_k", 0.0, True, 0, 0, 0)]
    validate(pts, header)
    with pytest.raises(FrontError):
        validate(pts, dict(header, min_weight=1))
    with pytest.raises(FrontError):
        validate([], header)


def test_knees_of_a_front(sepsis):
    f = compute_front(sepsis, 36)
    assert knee_in_window(f, 27) == 21                                   # main window of Sepsis
    assert knee_in_window(f, 27, "marginal_gain") is None                # every step gains >= 2 %
    assert knee_in_window(f, 27, "marginal_gain", threshold_pct=5) == 21    # 6.0 % then 3.7 % per edge
    out = knees(f, {"main": 27, "wide": 34}, detectors=("kneedle", "l_method"))
    assert [(k.window, k.detector, k.k_star, k.n_points) for k in out] == [
        ("main", "kneedle", 21, 10), ("main", "l_method", 20, 10), ("wide", "kneedle", 23, 17),
        ("wide", "l_method", 20, 17)]
    assert isinstance(f, Front)
