"""streams, round six: tasks shown as symbols. Private code (not network 0.3) for steps 1-4 and 6; step 5 uses network 0.3.

One hidden layer of tanh neurons, a softmax answer (a choice among 13 answer symbols), cross-entropy, Adam.
Input nodes (one block each; a block is all zero when its channel is not shown):
  number channel   2 nodes: a and b as one number each, 2v/7-1 (the 'magnitude' code of the task ladder)
  symbol channel   16 nodes: position 1 one-hot over digits 0..7, position 2 one-hot over digits 0..7
  operator         4 nodes, one per task: add, less, equal, succ (b is a+1)
Answer symbols: 0..10 are digits, 11 is Y, 12 is N.

Compute = multiply-adds actually performed: a connection costs one multiplication and one addition on a question only
when its source value is not exactly zero. Training step: forward + backward (twice forward); every mastery test is a
forward pass over all questions it tests.
"""
from __future__ import annotations

import numpy as np

OPS = ["add", "less", "equal", "succ"]
NV = 13            # answer symbols
Y, N_ = 11, 12
D_IN = 2 + 16 + 4


def questions(task, nmax=8):
    """-> a, b arrays, answer array (answer symbol index)."""
    rows = []
    for a in range(nmax):
        for b in range(nmax):
            if task == "add":
                ans = a + b
            elif task == "less":
                ans = Y if a < b else N_
            elif task == "equal":
                ans = Y if a == b else N_
            else:
                ans = Y if b == a + 1 else N_
            rows.append((a, b, ans))
    r = np.array(rows)
    return r[:, 0], r[:, 1], r[:, 2]


def feats(a, b, op, chan):
    n = len(a)
    X = np.zeros((n, D_IN))
    i = np.arange(n)
    if chan == "num":
        X[:, 0] = 2.0 * a / 7 - 1
        X[:, 1] = 2.0 * b / 7 - 1
    else:
        X[i, 2 + a] = 1.0
        X[i, 10 + b] = 1.0
    X[:, 18 + op] = 1.0
    return X


def task_data(task, chan, nmax, shuffle_answers=None):
    a, b, y = questions(task, nmax)
    if shuffle_answers is not None:
        y = y[shuffle_answers.permutation(len(y))]
    return feats(a, b, OPS.index(task), chan), y


class Net:
    def __init__(self, h, rng, d_in=D_IN, n_out=NV):
        self.rng = rng
        self.W = rng.normal(0, 0.5, (d_in, h))
        self.b = np.zeros(h)
        self.Wo = rng.normal(0, 0.3, (h, n_out))
        self.bo = np.zeros(n_out)
        self.compute = 0.0
        self.steps = 0

    @property
    def h(self):
        return self.W.shape[1]

    def memory(self):
        return self.W.size + self.b.size + self.Wo.size + self.bo.size

    def grow(self, k):
        d_in, h = self.W.shape
        self.W = np.hstack([self.W, self.rng.normal(0, 0.5, (d_in, k))])
        self.b = np.concatenate([self.b, np.zeros(k)])
        self.Wo = np.vstack([self.Wo, self.rng.normal(0, 0.1, (k, self.Wo.shape[1]))])

    def forward(self, X):
        Hh = np.tanh(X @ self.W + self.b)
        return Hh, Hh @ self.Wo + self.bo

    def charge_forward(self, X):
        self.compute += float(np.count_nonzero(X) * self.h + len(X) * self.h * self.Wo.shape[1])

    def predict(self, X, count=True):
        if count:
            self.charge_forward(X)
        return self.forward(X)[1].argmax(1)

    def accuracy(self, X, y, count=True):
        return float((self.predict(X, count) == y).mean())

    def train(self, X, y, max_steps=4000, lr=0.02, test_every=10, stop_at=1.0, only_rows=None):
        """Full-batch Adam on cross-entropy. Stops at the first test where accuracy >= stop_at. Returns steps used or None."""
        params = ["W", "b", "Wo", "bo"]
        m = {p: np.zeros_like(getattr(self, p)) for p in params}
        v = {p: np.zeros_like(getattr(self, p)) for p in params}
        n = len(X)
        Yh = np.zeros((n, self.Wo.shape[1]))
        Yh[np.arange(n), y] = 1.0
        for t in range(1, max_steps + 1):
            Hh, lg = self.forward(X)
            lg = lg - lg.max(1, keepdims=True)
            P = np.exp(lg)
            P /= P.sum(1, keepdims=True)
            dl = (P - Yh) / n
            gWo = Hh.T @ dl
            gbo = dl.sum(0)
            dH = (dl @ self.Wo.T) * (1 - Hh ** 2)
            gW = X.T @ dH
            gb = dH.sum(0)
            self.compute += 3.0 * (np.count_nonzero(X) * self.h + n * self.h * self.Wo.shape[1])
            self.steps += 1
            if only_rows is not None:      # train only these input rows of W (a new channel); everything else frozen
                keep = np.zeros_like(gW); keep[only_rows] = 1.0
                gW, gb, gWo, gbo = gW * keep, gb * 0, gWo * 0, gbo * 0
            g = {"W": gW, "b": gb, "Wo": gWo, "bo": gbo}
            for p in params:
                m[p] = 0.9 * m[p] + 0.1 * g[p]
                v[p] = 0.999 * v[p] + 0.001 * g[p] ** 2
                setattr(self, p, getattr(self, p) - lr * (m[p] / (1 - 0.9 ** t)) / (np.sqrt(v[p] / (1 - 0.999 ** t)) + 1e-8))
            if t % test_every == 0 and self.accuracy(X, y) >= stop_at:
                return t
        return None


def min_size(X, y, rng_seed, sizes=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24), max_steps=4000, lr=0.02):
    """Smallest hidden count (from the list) at which a fresh network masters (X, y). Returns (net, steps, search compute)."""
    search = 0.0
    for h in sizes:
        net = Net(h, np.random.default_rng(rng_seed * 1000 + h))
        s = net.train(X, y, max_steps=max_steps, lr=lr)
        search += net.compute
        if s is not None:
            return net, s, search
    return None, None, search


def hidden(net, X):
    return net.forward(X)[0]
