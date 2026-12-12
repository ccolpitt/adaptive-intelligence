"""Run one sequence of tasks on one network under one arm. Used by every experiment in this folder.

arm = (wiring, protection): wiring in {inputs, all, vec}; protection in {none, freeze, vec, vec_task}.
Returns per-mark measurements and the finished network (for the record checks and the region analysis).
"""
import numpy as np
from vlib import *


def all_hidden(net):
    return list(range(net.H))


def run_sequence(seed, Y, n_in, wiring="all", protection="freeze", lam=10.0, floor=0.2, k=3, m=3, marks=(8, 16, 32),
                 hmax=64, max_steps=3000, rate=0.5, window=100, keep_marks_net=False, prune=None):
    rng = np.random.default_rng(seed)
    K = Y.shape[1]
    x = truth_table_inputs(n_in)
    Q = x.shape[0]
    net = Net(n_in, K, hmax, rng)
    led = Ledger()
    wire = {"inputs": wire_inputs, "all": wire_all, "vec": make_wire_vec(k, m)}[wiring]
    prot = None
    if protection == "vec":
        prot = make_prot_vec(lam, None)
    elif protection == "vec_task":
        prot = make_prot_vec(lam, floor)
    use_vectors = wiring == "vec" or protection in ("vec", "vec_task") or prune == "record"
    rows, snaps, learned = [], {}, []
    removed_total = 0
    for t in range(K):
        if protection == "freeze":
            freeze_dependents(net)
        c0, h0 = led.compute, net.H
        st = learn_task(net, x, Y, t, all_hidden(net), wire, led, rate=rate, window=window, max_steps=max_steps,
                        protect=prot)
        removed = 0
        if prune and st is not None:
            removed = prune_output(net, x, Y, t, led, prune, rng)
            removed_total += removed
        rows.append(dict(task=t + 1, steps=st, new_nodes=net.H - h0, hidden=net.H, work=led.compute - c0))
        learned.append(st is not None)
        if (t + 1) in marks:
            led.test(net, Q, list(range(t + 1)))
            acc = [net.accuracy(x, Y, u) for u in range(t + 1)]
            snaps[t + 1] = dict(hidden=net.H, learned_when_taught=int(sum(learned)), kept=int(sum(a == 1.0 for a in acc)),
                                mean_acc=float(np.mean(acc)), compute=led.compute, memory=net.memory(use_vectors),
                                connections=net.n_connections(), removed=removed_total)
    return dict(rows=rows, snaps=snaps), net
