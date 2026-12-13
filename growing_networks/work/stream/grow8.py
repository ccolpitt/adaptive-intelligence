"""grow8: a growth rule that starts with 2 hidden neurons and NO delayed connection and adds, when learning stalls, either an
ordinary part (a new hidden neuron reading the current symbol) or a delayed connection (a hidden-to-hidden link carrying a
neuron's last value, or a delayed input link carrying the symbol read 1 to 4 steps ago into one neuron).
Rule: after every block of 25 Adam steps, if the training loss on the last symbol fell by less than 3% over the last 2 blocks
(and at least 3 blocks passed since the last addition), the network is stalled.  A pool of candidates is drawn
(2 new neurons, 4 hidden links, 4 input links, all absent so far).  'scored' tries each for 15 steps on a copy and keeps the copy
with the largest  (loss fall in the probe) / (multiply-adds per symbol read that the candidate adds permanently).
The probe work is counted.  'random' keeps a randomly drawn candidate without probing.  'ordinary' draws only new neurons (scored).
"""
import copy
import numpy as np
from sl8 import *

HMAX = 24
LAGS = 4


def new_net(rng, cls, h0=2, d=4):
    net = Net(HMAX, d, rng, cls, K=LAGS, rec=None, win=0)
    net.act[:] = 0
    net.act[:h0] = 1
    off = np.nonzero(net.act == 0)[0]
    net.W0[:, off] = 0
    net.b[off] = 0
    net.Wo[off, :] = 0
    return net


def candidates(net, rng, kinds=("neuron", "hlink", "ilink"), n=(2, 4, 4)):
    act = np.nonzero(net.act)[0]
    off = np.nonzero(net.act == 0)[0]
    out = []
    if "neuron" in kinds and len(off):
        for _ in range(n[0]):
            out.append(("neuron", int(off[0]), None))
    if "hlink" in kinds:
        free = [(int(m), int(i)) for m in act for i in act if net.Mh[m, i] == 0]
        for k in rng.permutation(len(free))[:n[1]]:
            out.append(("hlink", free[k][0], free[k][1]))
    if "ilink" in kinds:
        free = [(int(j), int(i)) for j in range(LAGS) for i in act if net.Mj[j, i] == 0]
        for k in rng.permutation(len(free))[:n[2]]:
            out.append(("ilink", free[k][0], free[k][1]))
    return out


def apply(net, cand, rng):
    kind, a, b = cand
    if kind == "neuron":
        net.act[a] = 1
        net.W0[:, a] = rng.normal(0, 0.5, net.d)
        net.b[a] = 0
        net.Wo[a, :] = rng.normal(0, 0.3, len(net.classes))
        return net.d + len(net.classes)
    if kind == "hlink":
        net.Mh[a, b] = 1
        net.Wh[a, b] = rng.normal(0, 0.3)
        return 1
    net.Mj[a, b] = 1
    net.Wj[a, :, b] = rng.normal(0, 0.5, net.d)
    return net.d


def run(S, rng, cls, mode="scored", lr=0.03, block=25, probe=15, compute_cap=6.0e9, max_events=70, kinds=None):
    net = new_net(rng, cls)
    kinds = kinds or (("neuron",) if mode == "ordinary" else ("neuron", "hlink", "ilink"))
    losses = [net.loss_last(S)]
    since, events, done = 0, [], None
    while net.compute < compute_cap and len(events) <= max_events:
        net.train(S, block, lr, last_only=True, stop=None, persist=True)
        net.compute += net.sentence_cost(S, True)
        losses.append(net.loss_last(S))
        since += 1
        if net.acc_last(S) >= 1.0:
            done = net.steps
            break
        if since >= 3 and len(losses) >= 3 and (losses[-3] - losses[-1]) < 0.03 * losses[-3]:
            cands = candidates(net, rng, kinds)
            if not cands:
                continue
            if mode == "random":
                c = cands[int(rng.integers(len(cands)))]
                apply(net, c, rng)
                events.append((net.steps, c[0], c[1], c[2], losses[-1]))
            else:
                before = losses[-1]
                best = None
                probe_work = 0.0
                for c in cands:
                    clone = copy.deepcopy(net)
                    extra = apply(clone, c, rng)
                    clone.train(S, probe, lr, last_only=True, stop=None, persist=True)
                    probe_work += 3.0 * probe * clone.sentence_cost(S, True)
                    sc = (before - clone.loss_last(S)) / extra
                    if best is None or sc > best[0]:
                        best = (sc, c, clone)
                sc, c, clone = best
                comp = net.compute + probe_work
                net = clone
                net.compute = comp
                events.append((net.steps, c[0], c[1], c[2], before))
            since = 0
    n_i = int(net.Mj.sum())
    n_h = int(net.Mh.sum())
    lags = [int(j) + 1 for j in range(LAGS) for i in range(HMAX) if net.Mj[j, i]]
    return dict(mastered=done is not None, steps=done, compute=net.compute, hidden=net.nact, input_links=n_i, hidden_links=n_h,
                events=events, lags=lags, net=net)


if __name__ == "__main__":
    import time
    rows = all_rows(KINDS)
    cls = classes_of(rows, last_only=True)
    for mode in ("scored", "random", "ordinary"):
        t = time.time()
        r = run(rows, np.random.default_rng(9100), cls, mode)
        print(mode, {k: v for k, v in r.items() if k not in ("net", "events")}, "events", len(r["events"]), [e[1] for e in r["events"]], round(time.time() - t), "s", flush=True)
