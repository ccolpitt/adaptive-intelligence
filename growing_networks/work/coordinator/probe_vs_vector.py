"""Is a stored node vector worth having, or is a quick look at the finished network just as good?

A check by the coordinator, built on the `vectors` agent's code (growing_networks/work/vectors). Not a registered
experiment. For every (task, hidden node) pair it compares five ways of saying "this node supports this task" against
the ground truth, which is switching the node off and counting the questions that go wrong.

  record       the stored node vector: a running average of |activation x gradient| gathered while the task was trained
               (no extra passes; costs one stored number per node per task)
  fresh        |activation x gradient| recomputed on the finished network (one forward and one backward pass per task)
  fires        how strongly the node is active on the questions: mean |activation| (one forward pass, no answers needed)
  fires_x_out  mean |activation| times the size of the node's direct connection to the task's output (one forward pass)
  agrees       how well the node's activation lines up with the task's answers: |correlation| (one forward pass)

Run:  cd growing_networks/work/vectors && taskset -c 12 ../../../.venv/bin/python ../coordinator/probe_vs_vector.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from vrun import *  # noqa: E402,F401
from v001_record import auc, spearman  # noqa: E402

SEEDS = list(range(7000, 7010))
METHODS = ("record", "fresh", "fires", "fires_x_out", "agrees")


def scores(net, x, Y, t, Ht):
    _, _, attr, _, _ = net.fwd_bwd(x, Y[:, t], t, want_attr=True)
    a = net.forward(x, outs=[t])
    hid = a[:, net.n_in:net.n_in + Ht]
    fires = np.abs(hid).mean(0)
    w_out = np.abs((net.W * net.M)[net.n_in:net.n_in + Ht, net.o_idx(t)])
    y = Y[:, t]
    hc = hid - hid.mean(0)
    yc = y - y.mean()
    agrees = np.abs(hc.T @ yc) / (np.sqrt((hc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12)
    return dict(record=net.V[:Ht, t].copy(), fresh=attr[:Ht].copy(), fires=fires, fires_x_out=fires * w_out, agrees=agrees)


def one(seed, kind, K, protection):
    if kind == "random5":
        n_in = 5
        Y = random_tables(n_in, 32, np.random.default_rng(10_000 + seed))[:, :K]
    else:
        n_in = 6
        Y, _ = structured_tasks(np.random.default_rng(10_000 + seed))
        Y = Y[:, :K]
    r, net = run_sequence(seed, Y, n_in, wiring="all", protection=protection, marks=(K,))
    H_after = [row["hidden"] for row in r["rows"]]
    x = truth_table_inputs(n_in)
    Q = x.shape[0]
    S = {m: [] for m in METHODS}
    D, sp = [], {m: [] for m in METHODS}
    top = {m: [] for m in METHODS}
    for t in range(K):
        Ht = H_after[t]
        if Ht == 0:
            continue
        base = net.accuracy(x, Y, t)
        d = np.array([base - net.accuracy(x, Y, t, ablate=h) for h in range(Ht)])
        sc = scores(net, x, Y, t, Ht)
        D += list(d)
        for m in METHODS:
            S[m] += list(sc[m])
            s = spearman(sc[m], d)
            if s is not None:
                sp[m].append(s)
            if (d > 0).any():
                top[m].append(float(d[int(np.argmax(sc[m]))] > 0))
    D = np.array(D)
    strict = D >= 4.0 / Q                      # switching the node off makes at least 4 questions wrong
    out = dict(hidden=net.H, kept=r["snaps"][K]["kept"], pairs=int(len(D)), share_matter=float(strict.mean()))
    for m in METHODS:
        out[f"auc_{m}"] = auc(np.array(S[m]), strict)
        out[f"rank_{m}"] = float(np.mean(sp[m])) if sp[m] else None
        out[f"top1_{m}"] = float(np.mean(top[m])) if top[m] else None
    return out


def main():
    arms = {"random5, 16 tasks, frozen": ("random5", 16, "freeze"),
            "three skills on 6 inputs, 32 tasks, frozen": ("struct6", 32, "freeze"),
            "random5, 16 tasks, open weights": ("random5", 16, "none")}
    res = {}
    for name, (kind, K, prot) in arms.items():
        A = {}
        for s in SEEDS:
            for k, v in one(s, kind, K, prot).items():
                A.setdefault(k, []).append(v)
        med = lambda k: float(np.median([v for v in A[k] if v is not None]))  # noqa: E731
        res[name] = {k: med(k) for k in A}
        print(f"\n{name}: hidden {med('hidden'):.0f}, tasks still right {med('kept'):.0f} of {K}, pairs {med('pairs'):.0f}, "
              f"share of pairs where the node matters {med('share_matter'):.2f}")
        print(f"  {'method':12s} {'separates':>10s} {'rank agreement':>15s} {'top pick matters':>17s}")
        for m in METHODS:
            print(f"  {m:12s} {med('auc_' + m):10.3f} {med('rank_' + m):15.2f} {med('top1_' + m):17.2f}", flush=True)
    json.dump(dict(seeds=SEEDS, arms=res), open(os.path.join(os.path.dirname(__file__), "probe_vs_vector.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
