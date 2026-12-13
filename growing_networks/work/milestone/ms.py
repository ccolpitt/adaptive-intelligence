"""milestone (round six): total compute of B1..B4 on separate networks vs one shared network taught in sequence.
Learner: the `brackets` network (bnet.Net: two hidden layers, tanh, layer 2 reads inputs + layer 1, cross-entropy, Adam).
Compute counted in multiply-adds, dense: one forward pass of one question costs C (connections incl. biases);
a training step on q questions costs 3*C*q (forward + backward counted as 2x forward); a test on q questions costs C*q.
Memory: stored numbers = C (the weights). Peak during training = 3*C (weights + Adam's two running averages)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "brackets"))
import numpy as np, torch
from data import *; from bnet import *
torch.set_num_threads(1)
NAMES = ["B1", "B2", "B3", "B4"]
_T = {}


def tasks_common():
    if "c" not in _T: _T["c"] = common(NAMES)
    return _T["c"]


def tasks_own():
    if "o" not in _T: _T["o"] = {n: task(n) for n in NAMES}
    return _T["o"]


def right(net, x, y):
    with torch.no_grad():
        return ((net(x) > 0) == (y > 0)).all(1).float().mean().item()


def fit_alone(net, x, y, lr=0.03, max_steps=8000, check=25):
    C = net.connections(); Q = len(x)
    opt = torch.optim.Adam(net.parameters(), lr=lr); tgt = (y > 0).float()
    train = 0; test = 0; ok = False; s = 0
    for s in range(1, max_steps + 1):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), tgt)
        loss.backward(); opt.step(); train += 3 * C * Q
        if s % check == 0:
            test += C * Q
            if right(net, x, y) == 1.0: ok = True; break
    return dict(steps=s, ok=ok, train=train, test=test, tests=s // check, compute=train + test)


def make_net(N, nout, seed):
    n1, n2 = split(N); return Net(D, nout, n1, n2, None, seed=seed)


def teach_sequence(order, N, seed, T=None, lr=0.03, max_steps=8000, test_every=10, n_old=2, lazy=False,
                   shuffle_old=False, lr_new_boost=1.0):
    """One network of N hidden neurons; tasks taught in `order`. Mixed lessons: each step trains the new task plus the
    n_old old tasks that did worst at the last test (lazy: only old tasks that are below 1.0 at the last test).
    A stage ends when the new task and all old tasks are fully right at a test."""
    T = T or tasks_common(); nout = T[order[0]]["nout"]
    net = make_net(N, nout, seed); C = net.connections()
    data = {}
    for i, n in enumerate(order):
        y = T[n]["y"]
        if shuffle_old and i < len(order) - 1:
            g = torch.Generator().manual_seed(1000 * seed + i); y = y[torch.randperm(len(y), generator=g)]
        data[n] = (T[n]["x"], y)
    stages = []; all_ok = True
    for i, n in enumerate(order):
        old = order[:i]
        opt = torch.optim.Adam(net.parameters(), lr=lr * (lr_new_boost if i > 0 else 1.0))
        acc = {m: 0.0 for m in old}; train_new = train_old = test = 0; tests = 0; ok = False; s = 0
        lessons = old[-n_old:]
        for s in range(1, max_steps + 1):
            xs = [data[n][0]]; ys = [data[n][1]]
            for m in lessons: xs.append(data[m][0]); ys.append(data[m][1])
            x = torch.cat(xs); y = torch.cat(ys)
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), (y > 0).float())
            loss.backward(); opt.step()
            qn = len(data[n][0]); qo = len(x) - qn
            train_new += 3 * C * qn; train_old += 3 * C * qo
            if s % test_every == 0:
                a_new = right(net, *data[n]); test += C * qn
                for m in old:
                    acc[m] = right(net, *data[m]); test += C * len(data[m][0])
                tests += 1
                if a_new == 1.0 and all(v == 1.0 for v in acc.values()): ok = True; break
                ranked = sorted(old, key=lambda m: acc[m])
                lessons = [m for m in ranked[:n_old] if (acc[m] < 1.0 or not lazy)]
        stages.append(dict(task=n, steps=s, ok=ok, train_new=train_new, train_old=train_old, test=test, tests=tests,
                           compute=train_new + train_old + test))
        if not ok:
            all_ok = False; break
    final = {n: right(net, *data[n]) for n in order}
    return dict(order=order, N=N, C=C, stages=stages, all_ok=all_ok and all(v == 1.0 for v in final.values()),
                compute=sum(s["compute"] for s in stages), steps=sum(s["steps"] for s in stages),
                final=final, memory=C, peak=3 * C)


def teach_together(order, N, seed, T=None, lr=0.03, max_steps=8000, test_every=10):
    T = T or tasks_common(); nout = T[order[0]]["nout"]
    net = make_net(N, nout, seed); C = net.connections()
    x = torch.cat([T[n]["x"] for n in order]); y = torch.cat([T[n]["y"] for n in order]); Q = len(x)
    opt = torch.optim.Adam(net.parameters(), lr=lr); tgt = (y > 0).float(); train = test = 0; ok = False; s = 0
    for s in range(1, max_steps + 1):
        opt.zero_grad(); torch.nn.functional.binary_cross_entropy_with_logits(net(x), tgt).backward(); opt.step()
        train += 3 * C * Q
        if s % test_every == 0:
            test += C * Q
            if right(net, x, y) == 1.0: ok = True; break
    return dict(N=N, C=C, steps=s, all_ok=ok, compute=train + test, train=train, test=test, memory=C, peak=3 * C)


def alone(name, N, seed, own=True, lr=0.03):
    t = tasks_own()[name] if own else tasks_common()[name]
    net = make_net(N, t["nout"], seed)
    r = fit_alone(net, t["x"], t["y"], lr=lr); r.update(N=N, C=net.connections(), memory=net.connections()); return r
