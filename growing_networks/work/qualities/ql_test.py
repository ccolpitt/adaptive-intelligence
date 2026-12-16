"""Known-answer tests of the measuring kit (experiment q01). Each test has a case where the right value is known.
Run: taskset -c 3 .venv/bin/python -W ignore growing_networks/work/qualities/ql_test.py [seed ...]  (writes results/q01.json only when --write)"""
import sys, os, json, copy
import numpy as np, torch
import ql, cell

seeds = [int(a) for a in sys.argv[1:] if not a.startswith("--")] or [12300, 12301, 12302]
res = {}


def check(name, ok, detail=""):
    res.setdefault(name, []).append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + " " + str(detail), flush=True)


for seed in seeds:
    w = ql.World("arith", "ordered", seed); T = w.S["T"]
    net = ql.new_net(w, "fixed", seed); fresh = copy.deepcopy(net)
    # 1. a network taught nothing: head start 0, M equals M0 (excess 0), training accuracy near the chance level
    check("untaught_head_start_is_0", ql.head_start(net, fresh, w, T) == 0.0)
    M, M0, Mx = ql.world_model_score(net, w, seed, fresh)
    check("untaught_world_model_excess_is_0", abs(Mx) < 1e-9, (M, M0))
    check("untaught_not_learned", ql.train_accuracy(net, w, T) < 0.3, ql.train_accuracy(net, w, T))
    # 2. forward help with nothing taught first is exactly 0 (same seed, same design -> same exposures)
    Ea = ql.train(copy.deepcopy(net), w, ["add3"], "fixed", 3000, lr=0.003)["steps"]
    Eb = ql.train(copy.deepcopy(fresh), w, ["add3"], "fixed", 3000, lr=0.003)["steps"]
    check("forward_help_with_nothing_first_is_0", ql.forward_help(Eb, Ea) == 0.0, (Ea, Eb))
    # 3. a network taught the true answers: not memorised, held-back far above the commonest share; durability 1 when nothing is taught after
    n1 = copy.deepcopy(net); r = ql.train(n1, w, [T], "grown", 6000, lr=0.03, wd=0.003, wait=60) if False else ql.train(n1, w, [T], "fixed", 4000, lr=0.003)
    check("true_answers_learned", r["learned"])
    check("true_answers_not_memorised", not ql.is_memorised(n1, w, T), (ql.held_back_accuracy(n1, w, T), ql.commonest_share(w, T)))
    check("durability_is_1_when_nothing_taught_after", ql.durability(n1, w, T) == 1.0)
    # 4. a network taught SHUFFLED answers (control): every training question right, held-back no better than the commonest share + 0.1 -> memorised
    n2 = copy.deepcopy(fresh); r2 = ql.train(n2, w, [T], "fixed", 4000, lr=0.003, shuffle_seed=5)
    check("shuffled_answers_learned_and_memorised", r2["learned"] and ql.held_back_accuracy(n2, w, T) <= ql.commonest_share(w, T) + 0.1,
          (r2["learned"], ql.held_back_accuracy(n2, w, T), ql.commonest_share(w, T)))
    # 5. durability is below 1 after later tasks without practice (interference exists) and relearning saving is between the extremes
    n3 = copy.deepcopy(n1)
    for b in w.S["Bother"]: ql.train(n3, w, [b], "fixed", 3000, lr=0.003)
    D = ql.durability(n3, w, T)
    check("durability_falls_after_later_tasks", D < 1.0, D)
    check("relearning_saving_formula_extremes", ql.relearning_saving(100, 0) == 1.0 and ql.relearning_saving(100, 100) == 0.0)
    # 6. world-model score of a hand-made hidden layer: one neuron per value of the quantity -> reads 1.0; pure noise -> near the commonest share
    cols = w.wquantity(); col = cols[0]
    onehot = np.eye(int(col.max()) + 1)[col]
    check("reader_perfect_when_quantity_is_in_hidden", ql._reader_acc(onehot, col, seed) > 0.99)
    noise = np.random.default_rng(seed).standard_normal((len(col), 8))
    share = np.bincount(col).max() / len(col)
    check("reader_near_commonest_share_on_noise", ql._reader_acc(noise, col, seed) < share + 0.12, (ql._reader_acc(noise, col, seed), share))
    # 7. breadth is the plain mean
    check("breadth_is_mean", abs(ql.breadth([0.0, 1.0]) - 0.5) < 1e-12)
    # 8. the true quantity is true: a+b+c is the sum of the first three numbers of every add4 question, minus the last number
    ok = all(a - q[3] == q[0] + q[1] + q[2] for (f, a, q) in w.tasks[T])
    check("quantity_behind_add4_is_true", ok)
    bw = ql.World("bracket", "ordered", seed)
    ok = all((bw.S["w"](q) is not None) and (a == {0: bw.S["w"](q) + q[4], 1: bw.S["w"](q) - q[4], 2: bw.S["w"](q) * q[4]}[q[3]]) for (f, a, q) in bw.tasks["B2"])
    check("quantity_behind_bracket2_is_true", ok)
    gw = ql.World("grid", "ordered", seed)
    ok = all((a == 1) == (sum(q[:3]) < sum(q[3:])) for f, a, q in gw.tasks["lit_less"]) and all((a == 1) == (sum(q[:3]) == sum(q[3:])) for f, a, q in gw.tasks["lit_equal"])
    check("grid_answers_true", ok)
    cw = ql.World("count", "ordered", seed)
    ok = all(a == sum(q) for f, a, q in cw.tasks["count6"]) and all(a == sum(q[:4]) + sum(q[4:]) for f, a, q in cw.tasks["count6"])
    check("count_answers_true", ok)

allok = all(all(v) for v in res.values())
print("ALL PASS" if allok else "SOME FAIL", {k: sum(v) for k, v in res.items()})
