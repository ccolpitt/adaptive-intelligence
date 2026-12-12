"""Schedule harness with work as the unit of cost (round three). Same network rule as sched_harness.py.

Work = connection uses. Every question put to the network costs one use of every connection the network has at
that moment. A task has R questions (8 for three inputs). Charged:
  * practising a task for one step: R questions (weights do not make it cheaper),
  * looking at a task that was not practised (to learn its score or error): R questions,
  * trying a freezing decision (protect="dep"): one pass over each old task per hidden node tried.
Not charged: the final exam that ends the run (an outside scorer), and the loss of a practised task, which
the gradient step gives for nothing. Failed attempts count: a run that never masters everything runs to its
tail limit and pays for every step.

`look` is how often an unpractised task is looked at: 0 = free and instant (this reproduces sched_harness
exactly, a test checks it), L >= 1 = a task not practised in the last step is looked at again once L steps
have passed since the last look. The schedule only ever sees what has been looked at ("known" values).
`protect`: "none"; "all" = at each arrival freeze every hidden node's incoming strengths and bias (free);
"dep" = freeze only hidden nodes whose silencing breaks an introduced task (paid).
"""
from __future__ import annotations
import numpy as np
from growing_networks.core.network import Network
from growing_networks.work.language.sched_harness import (inputs_for, table, RATE, INIT, WIN, DROP, HMAX, NODE_IN, NODE_OUT,
                                                           CAP, FINAL, GAIN_WIN, _stable)


def run_trial(schedule, seq, seed, n_in=3, look=0, protect="none", cap=CAP, final=FINAL, rate=RATE,
              node_scale=NODE_IN, init=INIT):
    K = len(seq)
    X = inputs_for(n_in)
    R = len(X)
    rng = np.random.default_rng(seed)
    Y = np.stack([table(n, R) for n in seq], 1)
    net = Network(n_in, K)
    intro, born = [], {}
    ever = np.zeros(K, bool)
    last_practised, last_look = {}, {}
    hist, loss_hist, mast_hist = [], [], []
    k_loss = np.zeros(K)                 # what has been looked at: loss, score, mastered
    k_score = np.zeros(K)
    k_mast = np.zeros(K, bool)
    work = 0
    looks = 0
    examples = steps = 0

    def charge(n_tasks):
        nonlocal work
        work += n_tasks * R * int(net.n_connections)

    def out_id(t):
        return net.node_id[net.n_nodes - K + t]

    def freeze_node(h):
        for src in net.node_id:
            if net.has_connection(src, h):
                net.change_plasticity(-1.0, src=src, dst=h)
        net.change_plasticity(-1.0, node=h)

    def protect_now():
        if protect == "none" or not net.hidden_ids:
            return
        if protect == "all":
            for h in net.hidden_ids:
                freeze_node(h)
            return
        # "dep": silence each hidden node, ask each introduced task: pays one pass per node per task
        base = net.run(X)
        s0 = ((base > 0) == (Y > 0)).mean(0)
        for h in net.hidden_ids:
            o = net.run(X, silence=[h])
            s1 = ((o > 0) == (Y > 0)).mean(0)
            charge(len(intro))
            if any(s0[t] - s1[t] > 0 for t in intro):
                freeze_node(h)

    def introduce(t):
        protect_now()
        intro.append(t)
        born[t] = steps
        oid = out_id(t)
        for i in net.input_ids:
            net.add_connection(i, oid, float(rng.normal(0, init)))
        for h in net.hidden_ids:
            net.add_connection(h, oid, float(rng.normal(0, init)))

    introduce(0)
    tail_since = None
    first = True
    while True:
        out = net.run(X)
        diff_all = out - Y
        loss = 0.5 * (diff_all ** 2).sum(0) / R
        score = ((out > 0) == (Y > 0)).mean(0)
        mastered = score == 1.0
        n = len(intro)
        for t in intro:
            if mastered[t] and look == 0:
                ever[t] = True
        done_all = n == K and bool(all(mastered[t] for t in intro))          # outside exam, free
        if done_all or (tail_since is not None and steps - tail_since >= final):
            break
        # ---- what the learner gets to know
        for t in intro:
            if look == 0 or t not in last_look:
                k_loss[t], k_score[t], k_mast[t] = loss[t], score[t], mastered[t]
                last_look[t] = steps
            elif t not in last_practised or last_practised[t] != steps - 1:
                if steps - last_look[t] >= look:
                    k_loss[t], k_score[t], k_mast[t] = loss[t], score[t], mastered[t]
                    last_look[t] = steps
                    charge(1)
                    looks += 1
        for t in intro:
            if k_mast[t]:
                ever[t] = True
        obs = dict(t=steps, intro=list(intro), n=n, K=K, loss=k_loss.copy(), score=k_score.copy(), mastered=k_mast.copy(),
                   ever=ever, age={t: steps - born[t] for t in intro},
                   idle={t: steps - last_practised.get(t, born[t]) for t in intro},
                   gain={t: (loss_hist[-GAIN_WIN][t] - k_loss[t]) if len(loss_hist) >= GAIN_WIN and born[t] <= steps - GAIN_WIN else np.inf
                         for t in intro},
                   stable={t: _stable(mast_hist, t) for t in intro}, cap=cap)
        w, go = schedule(obs)
        if n < K and go:
            introduce(n)
            if n + 1 == K:
                tail_since = steps
            hist = []
            # a new task arrives: its first values are looked at free (its output is new)
            k_loss[n], k_score[n], k_mast[n] = loss[n], score[n], mastered[n]
            last_look[n] = steps
            continue
        if n == K and tail_since is None:
            tail_since = steps
        tot = float(sum(k_loss[t] for t in intro))
        hist.append(tot)
        if (len(hist) > WIN and tot > (1 - DROP) * hist[-1 - WIN] and not all(k_mast[t] for t in intro)
                and net.n_hidden < HMAX):
            hid = net.add_node(0.0)
            for i in net.input_ids:
                net.add_connection(i, hid, float(rng.normal(0, node_scale)))
            tgt = max(intro, key=lambda t: (k_loss[t], -t))
            net.add_connection(hid, out_id(tgt), float(rng.normal(0, NODE_OUT)))
            hist = []
            continue
        wv = np.zeros(K)
        for t, v in w.items():
            if v > 0:
                wv[t] = v
                last_practised[t] = steps
                examples += R
                charge(1)
                k_loss[t], k_score[t], k_mast[t] = loss[t], score[t], mastered[t]   # byproduct of the step
                last_look[t] = steps
        y = out - diff_all * wv
        net.gradient_step(X, y, rate)
        loss_hist.append(k_loss.copy())
        mast_hist.append(k_mast.copy())
        steps += 1
    out = net.run(X)
    score = ((out > 0) == (Y > 0)).mean(0)
    return dict(mastered=int((score == 1.0).sum()), K=K, ever=int(ever.sum()), examples=examples, steps=steps,
                hidden=net.n_hidden, conns=int(net.n_connections), all_mastered=bool((score == 1.0).all()),
                work=int(work), looks=looks, work_per_answer=int(net.n_connections))
