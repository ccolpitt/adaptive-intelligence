"""A shared network with a learned short description (a list of numbers) per task.

    inputs = the 3 question inputs (+1/-1) and the task's d description numbers
    one hidden layer of tanh nodes, ONE shared output node (tanh), error = half the mean squared difference
    the description numbers are parameters, moved by the same error signal and the same step size as every strength.

Everything here is plain numpy and sits in this folder; growing_networks/core is not used or changed.
"""
from __future__ import annotations

import numpy as np

from growing_networks.work.language import sched_tasks as T

X3 = np.array([[1.0 if v else -1.0 for v in r] for r in T.ROWS])       # [8, 3]
def targets(number):
    return np.where(T.bits(number), 1.0, -1.0)                       # [8]


class Net:
    def __init__(self, n_tasks, d=4, hidden=16, seed=0, e_scale=0.1, w_scale=0.5):
        r = np.random.default_rng(seed)
        self.d, self.H = d, hidden
        self.W1 = r.normal(0, w_scale, (3 + d, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = r.normal(0, w_scale, hidden)
        self.b2 = 0.0
        self.E = r.normal(0, e_scale, (n_tasks, d)) if d else np.zeros((n_tasks, 0))

    def forward(self, x, e):
        z = np.concatenate([x, e], 1) @ self.W1 + self.b1
        h = np.tanh(z)
        out = np.tanh(h @ self.W2 + self.b2)
        return h, out

    def grads(self, x, e, y, w=None):
        """Gradients of 0.5*mean((out-y)^2) (weights w per row, default all ones, normalised by row count)."""
        n = len(y)
        w = np.ones(n) if w is None else w
        h, out = self.forward(x, e)
        dout = w * (out - y) / n * (1 - out ** 2)
        gW2 = h.T @ dout
        gb2 = dout.sum()
        dh = np.outer(dout, self.W2) * (1 - h ** 2)
        inp = np.concatenate([x, e], 1)
        gW1 = inp.T @ dh
        gb1 = dh.sum(0)
        gin = dh @ self.W1.T                                          # gradient wrt the inputs [n, 3+d]
        ge = gin[:, 3:]
        loss = float(0.5 * (w * (out - y) ** 2).sum() / n)
        return loss, out, dict(W1=gW1, b1=gb1, W2=gW2, b2=gb2), ge


def make_batch(tasks_idx, numbers):
    """All 8 questions of every listed task: x [n,3], task index per row, y [n]."""
    xs, ts, ys = [], [], []
    for ti in tasks_idx:
        xs.append(X3); ts += [ti] * 8; ys.append(targets(numbers[ti]))
    return np.concatenate(xs), np.array(ts), np.concatenate(ys)


def train(net, tasks_idx, numbers, steps, rate=0.5, learn_net=True, learn_e=True, log_every=0):
    x, t, y = make_batch(tasks_idx, numbers)
    hist = []
    for s in range(steps):
        loss, out, g, ge = net.grads(x, net.E[t], y)
        if learn_net:
            net.W1 -= rate * g["W1"]; net.b1 -= rate * g["b1"]; net.W2 -= rate * g["W2"]; net.b2 -= rate * g["b2"]
        if learn_e and net.d:
            np.add.at(net.E, t, -rate * ge * 1.0)
        if log_every and s % log_every == 0:
            hist.append((s, loss))
    return hist


def mastered(net, tasks_idx, numbers):
    x, t, y = make_batch(tasks_idx, numbers)
    _, out = net.forward(x, net.E[t])
    ok = ((out > 0) == (y > 0)).reshape(len(tasks_idx), 8)
    return ok.all(1)


def fit_description(net, number, rows, steps, rate=0.5, start=None, d=None, stop_when_all=False):
    """With the network frozen, find a description for a new task from the listed question rows (indices 0..7).
    Returns (description, steps used, steps until all 8 questions are right or None, accuracy on all 8, accuracy on the unseen rows)."""
    y_all = targets(number)
    e = np.array(start if start is not None else np.zeros(net.d), float)[None, :].copy()
    x = X3[rows]; y = y_all[rows]
    first = None
    for s in range(steps + 1):
        _, out_all = net.forward(X3, np.repeat(e, 8, 0))
        if first is None and ((out_all > 0) == (y_all > 0)).all():
            first = s
            if stop_when_all:
                break
        if s == steps:
            break
        loss, out, g, ge = net.grads(x, np.repeat(e, len(rows), 0), y)
        e -= rate * ge.sum(0, keepdims=True)
    ok = ((out_all > 0) == (y_all > 0))
    unseen = [i for i in range(8) if i not in rows]
    return e[0], steps, first, float(ok.mean()), float(ok[unseen].mean()) if unseen else float("nan")


def scratch(number, rows, steps, hidden=16, seed=0, rate=0.5, stop_when_all=False):
    """A fresh network of the same size with no description inputs, taught on the listed rows only."""
    net = Net(1, d=0, hidden=hidden, seed=seed)
    y_all = targets(number)
    x = X3[rows]; y = y_all[rows]
    first = None
    for s in range(steps + 1):
        _, out_all = net.forward(X3, np.zeros((8, 0)))
        if first is None and ((out_all > 0) == (y_all > 0)).all():
            first = s
            if stop_when_all:
                break
        if s == steps:
            break
        loss, out, g, _ = net.grads(x, np.zeros((len(rows), 0)), y)
        net.W1 -= rate * g["W1"]; net.b1 -= rate * g["b1"]; net.W2 -= rate * g["W2"]; net.b2 -= rate * g["b2"]
    ok = ((out_all > 0) == (y_all > 0))
    unseen = [i for i in range(8) if i not in rows]
    return steps, first, float(ok.mean()), float(ok[unseen].mean()) if unseen else float("nan")
