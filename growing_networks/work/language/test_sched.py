"""Tests for the schedule harness, the task pool and the description network. Run:
    taskset -c 14 .venv/bin/python -m pytest growing_networks/work/language/test_sched.py -q
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import sched_harness as H, sched_tasks as T, descr as D

XOR_AB = [n for n in T.POOL if T.NAMES[n] == "xor(a,b)"][0]
AND_AB = [n for n in T.POOL if T.NAMES[n] == "and(a,b)"][0]


def test_pool_has_40_distinct_tasks_and_7_hard_ones():
    assert len(T.POOL) == 40 and len(T.HARD) == 7 and len(T.EASY) == 33


def test_distance_is_symmetric_and_zero_for_a_task_and_its_opposite():
    a, b = XOR_AB, [n for n in T.POOL if T.NAMES[n] == "same(a,b)"][0]
    assert T.distance(a, b) == 0 == T.distance(b, a)
    assert T.distance(a, AND_AB) == T.distance(AND_AB, a) > 0


def test_one_easy_task_needs_no_hidden_node_and_xor_needs_one():
    r = H.run_trial(H.SCHEDULES["seq_pure"], (AND_AB,), 0, n_in=3)
    assert r["all_mastered"] and r["hidden"] == 0
    rs = [H.run_trial(H.SCHEDULES["seq_pure"], (XOR_AB,), s, n_in=3) for s in range(5)]
    assert sum(r["all_mastered"] for r in rs) >= 4 and all(r["hidden"] >= 1 for r in rs if r["all_mastered"])


def test_same_seed_same_run():
    a = H.run_trial(H.SCHEDULES["slipped_first"], (XOR_AB, AND_AB), 3, n_in=3)
    b = H.run_trial(H.SCHEDULES["slipped_first"], (XOR_AB, AND_AB), 3, n_in=3)
    assert a == b


def test_with_one_task_every_schedule_gives_the_same_run_except_for_what_it_practises():
    base = H.run_trial(H.SCHEDULES["seq_pure"], (XOR_AB,), 1, n_in=3)
    for name in ("fastest", "slipped_first", "round_robin", "seq_mix_0.25", "fixed_mix_P2", "stable_intro"):
        assert H.run_trial(H.SCHEDULES[name], (XOR_AB,), 1, n_in=3)["steps"] == base["steps"] or name in ("fixed_mix_P2", "stable_intro")


def test_examples_are_questions_shown_times_tasks_practised():
    r = H.run_trial(H.SCHEDULES["seq_pure"], (AND_AB,), 0, n_in=3)
    assert r["examples"] == 8 * r["steps"]               # one task, 8 questions, every step
    r2 = H.run_trial(H.SCHEDULES["round_robin"], (AND_AB, XOR_AB), 0, n_in=3)
    assert r2["examples"] <= 16 * r2["steps"]


def test_forced_introduction_brings_every_task_in():
    seq = tuple(T.POOL[:4])
    r = H.run_trial(H.SCHEDULES["unfinished_first"], seq, 0, n_in=3, intro_every=5, final=50)
    assert r["K"] == 4 and r["steps"] >= 15            # three introductions, five steps apart, then the tail


def test_description_network_gradient_matches_finite_differences():
    n = D.Net(5, d=4, hidden=6, seed=1)
    x, t, y = D.make_batch(range(5), T.POOL[:5])
    _, _, g, ge = n.grads(x, n.E[t], y)
    eps = 1e-6
    n.W1[2, 3] += eps; l1 = n.grads(x, n.E[t], y)[0]; n.W1[2, 3] -= 2 * eps; l2 = n.grads(x, n.E[t], y)[0]; n.W1[2, 3] += eps
    assert abs((l1 - l2) / 2 / eps - g["W1"][2, 3]) < 1e-6
    n.E[t[0], 1] += eps; l1 = n.grads(x, n.E[t], y)[0]; n.E[t[0], 1] -= 2 * eps; l2 = n.grads(x, n.E[t], y)[0]; n.E[t[0], 1] += eps
    assert abs((l1 - l2) / 2 / eps - ge[t == t[0], 1].sum()) < 1e-6


def test_named_schedules_written_as_genomes_give_identical_runs():
    from growing_networks.work.language import sched_space as S
    rng = np.random.default_rng(4)
    for q in range(3):
        h, e = T.draw_set(rng, 4)
        seq = T.order_random(rng, h, e)
        for nm, g in S.NAMED.items():
            a = H.run_trial(H.SCHEDULES[nm], seq, 40 + q, n_in=3)
            b = H.run_trial(S.make(g), seq, 40 + q, n_in=3)
            assert a == b, (nm, seq)


def test_space_is_listed_and_every_genome_runs():
    from growing_networks.work.language import sched_space as S
    sp = S.space()
    assert len(sp) == len({S.name(g) for g in sp}) > 50
    seq = tuple(T.POOL[:3])
    for g in sp[::7]:
        H.run_trial(S.make(g), seq, 0, n_in=3, final=30)
