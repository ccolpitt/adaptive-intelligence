"""Step 6: held-back sums. add over digits 0..5 (36 questions); train on 24, test on the other 12."""
from __future__ import annotations
import copy
import numpy as np
from sl import *
from emb import EmbNet

NMAX = 6
SYM_ROWS = list(range(2, 18))


def split(seed, n_test=12):
    rng = np.random.default_rng(seed + 5000)
    a, b, y = questions("add", NMAX)
    n = len(a)
    while True:
        idx = rng.permutation(n)
        te, tr = idx[:n_test], idx[n_test:]
        if (set(a[tr]) == set(range(NMAX)) and set(b[tr]) == set(range(NMAX)) and set(y[te]) <= set(y[tr])):
            return tr, te


def baselines(a, b, y, tr, te):
    """commonest trained answer; the answer of the nearest trained question (city-block distance on the digits; first of ties);
    the swapped pair's answer if it was trained (a+b = b+a), else the nearest."""
    common = np.bincount(y[tr]).argmax()
    near, swp = [], []
    for i in te:
        d = np.abs(a[tr] - a[i]) + np.abs(b[tr] - b[i])
        nearest = y[tr][np.argmin(d)]
        near.append(nearest)
        j = np.where((a[tr] == b[i]) & (b[tr] == a[i]))[0]
        swp.append(y[tr][j[0]] if len(j) else nearest)
    return dict(common=float((y[te] == common).mean()), nearest=float((np.array(near) == y[te]).mean()),
                swapped_else_nearest=float((np.array(swp) == y[te]).mean()))


def number_phase(seed, tr, shuffled_like=None):
    """Smallest network (size from SIZES) that masters the trained sums from numbers; or, for the control, the same size trained
    for the same number of steps on the trained sums with the answers shuffled among the questions."""
    a, b, y = questions("add", NMAX)
    Xn = feats(a, b, 0, "num")
    if shuffled_like is None:
        net, s, _ = min_size(Xn[tr], y[tr], seed, sizes=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24))
        return net, s
    h, s = shuffled_like
    net = Net(h, np.random.default_rng(seed * 1000 + h))
    yt = y[tr][np.random.default_rng(seed + 9).permutation(len(tr))]
    net.train(Xn[tr], yt, max_steps=s, stop_at=2.0)
    return net, s


def fit_emb(seed, h, tr, te, d=3, steps=3000, wd=0.01):
    a, b, y = questions("add", NMAX)
    op = np.zeros(len(a), int)
    net = EmbNet(h, d, np.random.default_rng(seed))
    net.train(a[tr], b[tr], op[tr], y[tr], steps, wd=wd)
    return net.acc(a[tr], b[tr], op[tr], y[tr]), net.acc(a[te], b[te], op[te], y[te])


def run_seed(seed):
    a, b, y = questions("add", NMAX)
    Xn, Xs = feats(a, b, 0, "num"), feats(a, b, 0, "sym")
    tr, te = split(seed)
    out = {"baselines": baselines(a, b, y, tr, te)}
    num, s_num = number_phase(seed, tr)
    if num is None:
        return None
    h = num.h
    out["h"] = h
    out["numbers"] = dict(train=num.accuracy(Xn[tr], y[tr], False), test=num.accuracy(Xn[te], y[te], False))
    # symbols alone, same size
    net = Net(h, np.random.default_rng(seed * 1000 + h + 1))
    net.train(Xs[tr], y[tr], 4000)
    out["onehot"] = dict(train=net.accuracy(Xs[tr], y[tr], False), test=net.accuracy(Xs[te], y[te], False))
    out["emb"] = dict(zip(("train", "test"), fit_emb(seed, h, tr, te)))
    # symbols after numbers on one network, all weights open; and with only the symbol rows free
    shuf, _ = number_phase(seed, tr, shuffled_like=(h, s_num))
    for tag, base in (("real", num), ("shuffled", shuf)):
        n = copy.deepcopy(base)
        n.W[SYM_ROWS] = np.random.default_rng(seed + 3).normal(0, 0.5, (len(SYM_ROWS), h))
        m = copy.deepcopy(n)
        s = n.train(Xs[tr], y[tr], 4000)
        out[f"sym_after_{tag}"] = dict(train=n.accuracy(Xs[tr], y[tr], False), test=n.accuracy(Xs[te], y[te], False), steps=s)
        s = m.train(Xs[tr], y[tr], 4000, only_rows=SYM_ROWS)
        out[f"symrows_after_{tag}"] = dict(train=m.accuracy(Xs[tr], y[tr], False), test=m.accuracy(Xs[te], y[te], False), steps=s)
    return out
