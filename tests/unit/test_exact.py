"""Exact MILP models (dfgx.exact): small graphs, checked against brute force."""
import itertools
import os
import random
import subprocess
import sys

import pytest

from dfgx.exact import (ExactModel, InfeasibleError, SCORE_MODULUS, canonical_among,
                        edge_score, enumerate_optima, fixed_k, highs_version, kmin_lexico, set_score)
from dfgx.model import DFG, Edge, Vertex
from dfgx.soundness import is_sound, is_spanning_subgraph

SOURCE, SINK = "source", "sink"


@pytest.fixture(scope="module")
def example(small_dfg):
    return small_dfg


def keys(edges):
    return sorted((e.from_vertex.name, e.to_vertex.name) for e in edges)


# --- the small DFG of conftest.py ---------------------------------------------------------
def test_small_dfg_kmin(example):
    r = kmin_lexico(example)
    assert (r.k, r.W) == (5, 20)
    assert r.certified and r.problem == "kmin_lexico"
    assert keys(r.edges) == [("A", "B"), ("B", "D"), ("C", "sink"), ("D", "C"), ("source", "A")]


@pytest.mark.parametrize("k, w_star, n_optima", [(5, 20, 1), (6, 23, 2), (7, 26, 1)])
def test_small_dfg_budgets(example, k, w_star, n_optima):
    model = ExactModel(example)
    r = model.fixed_k(k)
    assert (r.k, r.W, r.certified) == (k, w_star, True)
    enum = model.enumerate_optima(k)
    assert (enum.W, enum.n_optima, enum.complete, enum.stopped) == (w_star, n_optima, True, None)
    assert len({tuple(keys(o)) for o in enum.optima}) == n_optima
    canon = model.canonical_optimum(k, w_star, check_unique=True)
    best, unique = canonical_among(enum.optima)
    assert keys(canon.edges) == keys(enum.optima[best])
    assert unique and canon.unique
    assert canon.score == set_score(canon.edges) and canon.W == w_star


def test_result_fields(example):
    r = fixed_k(example, 6)
    assert r.highs_version == highs_version() and r.highs_version.count(".") == 2
    assert r.options["threads"] == 1 and r.options["random_seed"] == 0
    assert r.options["mip_rel_gap"] == 0.0 and r.options["mip_abs_gap"] == 0.0
    assert r.gap_setting == 0.0 and r.objective == r.W
    assert r.dual_bound >= r.W - 1e-6 and r.dual_bound - r.W < 1
    assert r.time_build >= 0 and r.time_run >= 0 and r.node_count >= 0
    sub = r.as_dfg()
    assert is_sound(sub) and is_spanning_subgraph(sub, example)
    assert keys(r.edges) == [(e.from_vertex.name, e.to_vertex.name) for e in r.edges]   # sorted


def test_infeasible_budgets(example):
    model = ExactModel(example)
    for k in (0, 4, 8):
        with pytest.raises(InfeasibleError):
            model.fixed_k(k)
    with pytest.raises(InfeasibleError):
        model.enumerate_optima(4)
    with pytest.raises(InfeasibleError):
        model.canonical_optimum(6, 24)            # above W*(6) = 23


def test_positive_gap_needs_certify_false(example):
    with pytest.raises(ValueError):
        fixed_k(example, 6, gap=0.01)
    r = fixed_k(example, 6, gap=0.01, certify=False)
    assert r.gap_setting == 0.01 and r.k == 6 and r.W <= 23


def test_enumeration_cap(example):
    # k = 6 has exactly 2 optima: cap 2 is enough to prove it; cap 1 lists one and stops at the
    # second, which shows that there are more than one
    enum = enumerate_optima(example, 6, cap=2)
    assert (enum.n_optima, enum.complete, enum.stopped) == (2, True, None)
    enum = enumerate_optima(example, 6, cap=1)
    assert (enum.n_optima, enum.complete, enum.stopped) == (1, False, "more than 1 optima")
    with pytest.raises(ValueError):
        enumerate_optima(example, 6, cap=0)


def test_enumeration_from_a_known_optimum(example):
    model = ExactModel(example)
    for k in (5, 6, 7):
        start = model.fixed_k(k)
        a, b = model.enumerate_optima(k), model.enumerate_optima(k, start=start)
        assert {frozenset(o) for o in a.optima} == {frozenset(o) for o in b.optima}
        assert b.optima[0] == start.edges and (b.W, b.complete) == (a.W, True)
    lex = model.kmin_lexico()
    assert model.enumerate_optima(lex.k, start=lex).n_optima == 1
    with pytest.raises(ValueError):
        model.enumerate_optima(7, start=model.fixed_k(6))
    enum = model.enumerate_optima(6, start=model.fixed_k(6), time_limit=0)
    assert (enum.n_optima, enum.complete, enum.stopped) == (1, False, "time limit")


@pytest.mark.parametrize("k, n_optima", [(5, 1), (6, 2), (7, 1)])
def test_reported_optimum_routes(example, k, n_optima):
    model = ExactModel(example)
    canon = model.canonical_optimum(k, model.fixed_k(k).W)
    r = model.reported_optimum(k)                                  # few optima: enumeration
    assert (r.route, r.n_optima, r.optima_complete, r.unique) == ("enumeration", n_optima, True, True)
    assert r.edges == canon.edges and r.score == canon.score and r.second_stage is None
    r = model.reported_optimum(k, enum_time_limit=0)               # straight to the second stage
    assert (r.route, r.n_optima, r.optima_complete, r.unique) == ("second_stage", 1, False, True)
    assert r.edges == canon.edges and r.second_stage.problem == "canonical"
    r = model.reported_optimum(k, max_optima=1, check_unique=False)
    assert r.route == ("enumeration" if n_optima == 1 else "second_stage")
    assert r.edges == canon.edges and r.n_optima == 1
    assert r.unique is (True if n_optima == 1 else None)
    assert r.W == r.w_star_solve.W and is_sound(r.as_dfg())


def test_self_loops_are_ignored(example):
    loops = [Edge(v, v, 100) for v in example.vertices]
    with_loops = example.with_edges(list(example.edges) + loops)
    a, b = ExactModel(example), ExactModel(with_loops)
    assert a.m == b.m == 7
    for k in (5, 6, 7):
        assert keys(a.fixed_k(k).edges) == keys(b.fixed_k(k).edges)
    assert (b.kmin_lexico().k, b.kmin_lexico().W) == (5, 20)


def test_unsound_input_is_rejected(example):
    edges = [e for e in example.edges if (e.from_vertex.name, e.to_vertex.name) != ("B", "D")]
    with pytest.raises(ValueError):
        ExactModel(example.with_edges(edges))


def test_tighten_does_not_change_optima(example):
    for k in (5, 6, 7):
        assert ExactModel(example, tighten=False).fixed_k(k).W == ExactModel(example).fixed_k(k).W


def test_input_order_does_not_matter(example):
    rng = random.Random(7)
    base = ExactModel(example)
    for _ in range(3):
        vs, es = list(example.vertices), list(example.edges)
        rng.shuffle(vs)
        rng.shuffle(es)
        other = ExactModel(DFG(vs, es))
        assert other.edges == base.edges and other.vertices == base.vertices
        for k in (5, 6, 7):
            r1, r2 = base.fixed_k(k), other.fixed_k(k)
            assert r1.edges == r2.edges and r1.node_count == r2.node_count
            assert base.canonical_optimum(k, r1.W).edges == other.canonical_optimum(k, r1.W).edges


# --- edge scores of the canonical choice ---------------------------------------------------
def test_edge_score_is_pinned():
    # SHA-256 of the UTF-8 string "source␟target"; first 4 bytes, mod 2^20, plus 1
    assert edge_score("source", "A") == edge_score("source", "A")
    assert edge_score("A", "B") != edge_score("B", "A")
    values = [edge_score(u, v) for u, v in itertools.permutations("ABCDE", 2)]
    assert all(1 <= s <= SCORE_MODULUS for s in values)
    assert len(set(values)) == len(values)
    # pinned: SHA-256("A␟B") starts with efadf2a9; 0xefadf2a9 mod 2^20 + 1 = 914090
    assert (edge_score("|>", "[]"), edge_score("A", "B"), edge_score("source", "A")) == (152529, 914090, 478812)


def test_canonical_choice_ignores_hash_seed():
    from conftest import SMALL_DFG_TGF
    code = ("from dfgx.io.tgf import parse_tgf\nfrom dfgx.exact import canonical_optimum\n"
            f"d, _ = parse_tgf({SMALL_DFG_TGF!r})\n"
            "r = canonical_optimum(d, 6, 23)\n"
            "print(sorted((e.from_vertex.name, e.to_vertex.name) for e in r.edges), r.score)")
    outs = set()
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        outs.add(subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True,
                                text=True).stdout)
    assert len(outs) == 1


# --- brute force on random small DFGs ------------------------------------------------------
def random_sound_dfg(rng: random.Random, n_inner: int, n_extra: int) -> DFG:
    names = [SOURCE] + [f"a{i}" for i in range(n_inner)] + [SINK]
    vs = [Vertex(n) for n in names]
    pairs = set()
    order = names[1:-1]
    rng.shuffle(order)
    chain = [SOURCE] + order + [SINK]
    pairs.update(zip(chain, chain[1:]))                        # one start-end path through all
    candidates = [(u, v) for u in names[:-1] for v in names[1:] if u != v and (u, v) not in pairs]
    pairs.update(rng.sample(candidates, min(n_extra, len(candidates))))
    weights = [1, 2, 2, 3, 5, 5, 8]                            # repeated weights: ties
    return DFG(vs, [Edge(Vertex(u), Vertex(v), rng.choice(weights)) for u, v in sorted(pairs)])


def brute_force(dfg: DFG):
    """{k: (W*, [optimal edge sets])} over all sound spanning sub-DFGs."""
    best = {}
    for k in range(1, dfg.edge_count + 1):
        for subset in itertools.combinations(dfg.edges, k):
            sub = dfg.with_edges(subset)
            if not is_sound(sub, SOURCE, SINK):
                continue
            W = sum(e.weight for e in subset)
            w0, sets = best.get(k, (-1, []))
            if W > w0:
                best[k] = (W, [subset])
            elif W == w0:
                sets.append(subset)
    return best


@pytest.mark.parametrize("seed", range(12))
def test_against_brute_force(seed):
    rng = random.Random(seed)
    dfg = random_sound_dfg(rng, n_inner=rng.randint(2, 4), n_extra=rng.randint(3, 7))
    truth = brute_force(dfg)
    model = ExactModel(dfg)
    k_min = min(truth)
    lex = model.kmin_lexico()
    assert (lex.k, lex.W) == (k_min, truth[k_min][0])
    for k in range(1, dfg.edge_count + 1):
        if k not in truth:
            with pytest.raises(InfeasibleError):
                model.fixed_k(k)
            continue
        w_star, sets = truth[k]
        assert model.fixed_k(k).W == w_star
        enum = model.enumerate_optima(k, cap=1000)
        assert enum.complete and enum.W == w_star
        assert sorted(tuple(keys(o)) for o in enum.optima) == sorted(tuple(keys(s)) for s in sets)
        canon = model.canonical_optimum(k, w_star, check_unique=True)
        best, unique = canonical_among(sets)
        assert canon.unique == unique
        if unique:
            assert keys(canon.edges) == keys(sets[best])
        for cap in (1, 2, 10):
            rep = model.reported_optimum(k, max_optima=cap)
            assert rep.optima_complete == (len(sets) <= cap)
            assert rep.n_optima == min(len(sets), cap)
            assert rep.route == ("enumeration" if len(sets) <= cap else "second_stage")
            assert rep.unique == unique
            if unique:
                assert keys(rep.edges) == keys(sets[best])


def test_timing_mode_records_weight_loss(example):
    with pytest.raises(ValueError):
        kmin_lexico(example, gap=1e-4)
    with pytest.raises(ValueError):
        fixed_k(example, 6, gap=-1.0, certify=False)
    r = kmin_lexico(example, gap=0.5, certify=False, reference_w=20)
    assert r.gap_setting == 0.5 and r.w_loss == 20 - r.W >= 0
    assert fixed_k(example, 6, reference_w=23).w_loss == 0
    assert fixed_k(example, 6).w_loss is None


def test_wrong_reference_is_detected(example):
    from dfgx.exact import SolverError
    with pytest.raises(SolverError):
        fixed_k(example, 6, reference_w=22)
