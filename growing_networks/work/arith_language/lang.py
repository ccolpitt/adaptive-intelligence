"""arith_language: one network, several kinds of arithmetic sentence, the last symbol predicted.
Private code (numpy). One shared set of symbol vectors E (one row per symbol, used at every position), three
fixed positions (slots), one tanh hidden layer, softmax over answer symbols, cross-entropy, Adam, full batch.
No memory is needed (every symbol is shown at its own fixed position at once), so there are no delayed connections.

Sentences (3 slots; the answer is the last symbol of the sentence and is what the network gives):
  less  a < b = T/F      slots (a, <, b)
  add   a + b = a+b      slots (a, +, b)
  sub   a - b = a-b      slots (a, -, b)  with a >= b
  next  next a = a+1     slots (next, a, pad)  a <= 6
  max   max a b = bigger slots (max, a, b)
Input symbols: digits 0..8 (index 0..8), '<' 9, '+' 10, '-' 11, 'next' 12, 'max' 13, pad 14.
Answer symbols: 0..15 are numbers, 16 is T, 17 is F.  Digits 0..7 are used in the main runs; 8 appears only in step 5.
Compute = multiply-adds performed: slot k costs d*h per question (3 slots), the output layer h*(answer symbols
the network has); training = 3 times forward per question per step; every mastery test (every 10 steps) is a forward pass.
"""
from __future__ import annotations
import numpy as np

KINDS = ["less", "add", "sub", "next", "max"]
OPSYM = {"less": 9, "add": 10, "sub": 11, "next": 12, "max": 13}
V = 15
T, F = 16, 17
NANS = 18


def sentences(kind, nmax=8):
    rows = []
    if kind == "next":
        for a in range(nmax - 1):
            rows.append((12, a, 14, a + 1))
    else:
        for a in range(nmax):
            for b in range(nmax):
                if kind == "less":
                    rows.append((a, 9, b, T if a < b else F))
                elif kind == "add":
                    rows.append((a, 10, b, a + b))
                elif kind == "sub" and a >= b:
                    rows.append((a, 11, b, a - b))
                elif kind == "max":
                    rows.append((13, a, b, max(a, b)))
    return np.array(rows, dtype=int)


def split(rows, rng, frac=1 / 3):
    n = len(rows)
    k = int(round(n * frac))
    p = rng.permutation(n)
    return rows[np.sort(p[k:])], rows[np.sort(p[:k])]      # train, held back


class Net:
    NAMES = ["E", "W", "b", "Wo", "bo"]

    def __init__(self, h, d, rng, classes):
        self.d, self.classes = d, list(classes)
        self.cmap = -np.ones(NANS, int)
        self.cmap[self.classes] = np.arange(len(self.classes))
        self.E = rng.normal(0, 0.5, (V, d))
        self.W = rng.normal(0, 0.5, (3, d, h))
        self.b = np.zeros(h)
        self.Wo = rng.normal(0, 0.3, (h, len(self.classes)))
        self.bo = np.zeros(len(self.classes))
        self.compute = 0.0
        self.steps = 0

    @property
    def h(self):
        return self.W.shape[2]

    def hidden(self, S):
        Z = self.b + sum(self.E[S[:, k]] @ self.W[k] for k in range(3))
        return np.tanh(Z)

    def logits(self, S):
        return self.hidden(S) @ self.Wo + self.bo

    def predict(self, S):
        return np.array(self.classes)[self.logits(S).argmax(1)]

    def acc(self, rows):
        return float((self.predict(rows[:, :3]) == rows[:, 3]).mean())

    def per_q(self):
        return 3 * self.d * self.h + self.h * len(self.classes)

    def train(self, rows, max_steps, lr=0.02, stop=True, train=None, emask=None, check=10, wd=0.0):
        """Full-batch Adam. Returns the first step (checked every `check`) at which every sentence in rows was right, else None.
        train: list of parameter names allowed to change (default all). emask: 0/1 per row of E, rows allowed to change."""
        S, y = rows[:, :3], self.cmap[rows[:, 3]]
        n = len(S)
        names = [p for p in self.NAMES if train is None or p in train]
        m = {p: np.zeros_like(getattr(self, p)) for p in names}
        v = {p: np.zeros_like(getattr(self, p)) for p in names}
        Y = np.zeros((n, len(self.classes)))
        Y[np.arange(n), y] = 1.0
        pq = self.per_q()
        done = None
        for t in range(1, max_steps + 1):
            Hh = self.hidden(S)
            lg = Hh @ self.Wo + self.bo
            lg -= lg.max(1, keepdims=True)
            P = np.exp(lg)
            P /= P.sum(1, keepdims=True)
            dl = (P - Y) / n
            g = {"Wo": Hh.T @ dl, "bo": dl.sum(0)}
            dZ = (dl @ self.Wo.T) * (1 - Hh ** 2)
            g["b"] = dZ.sum(0)
            gW = np.zeros_like(self.W)
            gE = np.zeros_like(self.E)
            for k in range(3):
                gW[k] = self.E[S[:, k]].T @ dZ
                np.add.at(gE, S[:, k], dZ @ self.W[k].T)
            g["W"] = gW + wd * self.W
            g["E"] = (gE if emask is None else gE * emask[:, None]) + wd * self.E
            self.compute += 3.0 * n * pq
            self.steps += 1
            for p in names:
                m[p] = 0.9 * m[p] + 0.1 * g[p]
                v[p] = 0.999 * v[p] + 0.001 * g[p] ** 2
                setattr(self, p, getattr(self, p) - lr * (m[p] / (1 - 0.9 ** t)) / (np.sqrt(v[p] / (1 - 0.999 ** t)) + 1e-8))
            if t % check == 0:
                self.compute += n * pq
                if done is None and self.acc(rows) >= 1.0:
                    done = t
                    if stop:
                        return done
        return done


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for u in np.unique(x):
        i = x == u
        if i.sum() > 1:
            r[i] = r[i].mean()
    return r


def spearman(x, y):
    a, b = rank(x), rank(y)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def all_rows(kinds, nmax=8):
    return np.concatenate([sentences(k, nmax) for k in kinds])


def classes_of(rows):
    return sorted(set(rows[:, 3].tolist()))
