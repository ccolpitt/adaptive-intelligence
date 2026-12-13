"""Shared pieces for the reuse experiments (st003, st004): one network, two ways of showing a number."""
from __future__ import annotations
import copy
import numpy as np
from sl import *

TASKS4 = [("add", 4), ("less", 8), ("equal", 8), ("succ", 8)]
SIZES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
KS = (0, 1, 2, 3, 4, 6, 8, 12, 16)


def data(tasks, chan, rng_shuffle=None):
    """tasks: list of (name, nmax). Returns X, y, and the digit pair (a, b) of every question."""
    Xs, ys, As, Bs = [], [], [], []
    for t, n in tasks:
        a, b, y = questions(t, n)
        Xs.append(feats(a, b, OPS.index(t), chan))
        ys.append(y)
        As.append(a)
        Bs.append(b)
    y = np.concatenate(ys)
    if rng_shuffle is not None:
        y = y[rng_shuffle.permutation(len(y))]
    return np.vstack(Xs), y, np.concatenate(As), np.concatenate(Bs)


def warm(net0, X, y, ks=KS, max_steps=4000, lr=0.02):
    """Smallest number of NEW hidden neurons k (from ks) such that net0 plus k masters (X, y), all weights open.
    Returns (net, k, steps, compute of the successful run, search compute)."""
    search = 0.0
    for k in ks:
        n = copy.deepcopy(net0)
        n.compute = 0.0
        n.steps = 0
        n.grow(k)
        s = n.train(X, y, max_steps=max_steps, lr=lr)
        search += n.compute
        if s is not None:
            return n, k, s, n.compute, search
    return None, None, None, None, search


def first_phase(X, y, seed, shuffled, ref_size=None, ref_steps=None, sizes=SIZES):
    """Real: smallest fresh network that masters. Shuffled: a network of the same size trained the same number of steps
    on answers shuffled among the questions (a general warm start with no structure)."""
    if not shuffled:
        net, s, search = min_size(X, y, seed, sizes=sizes)
        return net, s, search
    net = Net(ref_size, np.random.default_rng(seed * 1000 + ref_size))
    net.train(X, y, max_steps=ref_steps, stop_at=2.0)
    return net, ref_steps, net.compute


def patterns(net, X, A, B, digits=range(8)):
    """Mean hidden activity over the questions in which the digit appears in either position."""
    H = net.forward(X)[0]
    return {v: H[(A == v) | (B == v)].mean(0) for v in digits if ((A == v) | (B == v)).any()}


def overlap(net, tasks):
    """Number v and symbol v: centred patterns (minus the mean over digits of that channel), cosine."""
    Xn, _, A, B = data(tasks, "num")
    Xs, _, _, _ = data(tasks, "sym")
    pn, ps = patterns(net, Xn, A, B), patterns(net, Xs, A, B)
    ds = sorted(set(pn) & set(ps))
    mn = np.mean([pn[v] for v in ds], 0)
    ms = np.mean([ps[v] for v in ds], 0)
    cn = {v: pn[v] - mn for v in ds}
    cs = {v: ps[v] - ms for v in ds}
    def cos(u, w):
        d = np.linalg.norm(u) * np.linalg.norm(w)
        return float(u @ w / d) if d > 1e-12 else 0.0
    same = [cos(cn[v], cs[v]) for v in ds]
    other = [cos(cn[v], cs[w]) for v in ds for w in ds if w != v]
    top1 = [int(max(ds, key=lambda w: cos(cn[v], cs[w])) == v) for v in ds]
    share_fire = float((np.abs(net.forward(np.vstack([Xn, Xs]))[0]) > 0.05).mean())
    return dict(same=float(np.mean(same)), other=float(np.mean(other)), top1=float(np.mean(top1)), n_digits=len(ds), fire=share_fire)
