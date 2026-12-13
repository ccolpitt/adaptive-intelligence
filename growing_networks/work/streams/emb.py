"""An embedding: each digit symbol has one short vector E[s], the same at both positions. Private code (see sl.py)."""
from __future__ import annotations
import numpy as np
from sl import NV, OPS, questions


def ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        idx = x == v
        if idx.sum() > 1:
            r[idx] = r[idx].mean()
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


class EmbNet:
    def __init__(self, h, d, rng, v=8, n_ops=4, n_out=NV, e_scale=0.5):
        self.rng, self.v = rng, v
        self.E = rng.normal(0, e_scale, (v, d))
        self.Wa = rng.normal(0, 0.5, (d, h))
        self.Wb = rng.normal(0, 0.5, (d, h))
        self.Wop = rng.normal(0, 0.5, (n_ops, h))
        self.b = np.zeros(h)
        self.Wo = rng.normal(0, 0.3, (h, n_out))
        self.bo = np.zeros(n_out)
        self.compute = 0.0
        self.steps = 0

    @property
    def h(self):
        return self.Wa.shape[1]

    def forward(self, a, b, op):
        Z = self.E[a] @ self.Wa + self.E[b] @ self.Wb + self.Wop[op] + self.b
        Hh = np.tanh(Z)
        return Hh, Hh @ self.Wo + self.bo

    def predict(self, a, b, op):
        return self.forward(a, b, op)[1].argmax(1)

    def acc(self, a, b, op, y):
        return float((self.predict(a, b, op) == y).mean())

    def train(self, a, b, op, y, steps, lr=0.02, stop_when_mastered=False, wd=0.0):
        """Full-batch Adam. Returns the first step (checked every 10) at which every question was right, or None."""
        names = ["E", "Wa", "Wb", "Wop", "b", "Wo", "bo"]
        m = {p: np.zeros_like(getattr(self, p)) for p in names}
        v = {p: np.zeros_like(getattr(self, p)) for p in names}
        n = len(a)
        d = self.E.shape[1]
        Yh = np.zeros((n, self.Wo.shape[1]))
        Yh[np.arange(n), y] = 1.0
        per_q = (2 * d + 1) * self.h + self.h * self.Wo.shape[1]
        done = None
        for t in range(1, steps + 1):
            Hh, lg = self.forward(a, b, op)
            lg = lg - lg.max(1, keepdims=True)
            P = np.exp(lg)
            P /= P.sum(1, keepdims=True)
            dl = (P - Yh) / n
            gWo = Hh.T @ dl
            gbo = dl.sum(0)
            dZ = (dl @ self.Wo.T) * (1 - Hh ** 2)
            gWa = self.E[a].T @ dZ
            gWb = self.E[b].T @ dZ
            gWop = np.zeros_like(self.Wop)
            np.add.at(gWop, op, dZ)
            gb = dZ.sum(0)
            gE = np.zeros_like(self.E)
            np.add.at(gE, a, dZ @ self.Wa.T)
            np.add.at(gE, b, dZ @ self.Wb.T)
            self.compute += 3.0 * n * per_q
            self.steps += 1
            g = dict(E=gE + wd * self.E, Wa=gWa, Wb=gWb, Wop=gWop, b=gb, Wo=gWo, bo=gbo)
            for p in names:
                m[p] = 0.9 * m[p] + 0.1 * g[p]
                v[p] = 0.999 * v[p] + 0.001 * g[p] ** 2
                setattr(self, p, getattr(self, p) - lr * (m[p] / (1 - 0.9 ** t)) / (np.sqrt(v[p] / (1 - 0.999 ** t)) + 1e-8))
            if t % 10 == 0:
                self.compute += n * per_q
                if done is None and self.acc(a, b, op, y) >= 1.0:
                    done = t
                    if stop_when_mastered:
                        return done
        return done


def pair_stats(E, digits, rng, n_perm=1000):
    """Spearman between |i-j| and the distance between vectors over pairs of digits; null from shuffled symbols."""
    digits = list(digits)
    pairs = [(i, j) for ii, i in enumerate(digits) for j in digits[ii + 1:]]
    dv = np.array([abs(i - j) for i, j in pairs], float)
    de = np.array([np.linalg.norm(E[i] - E[j]) for i, j in pairs])
    rho = spearman(dv, de)
    null = []
    for _ in range(n_perm):
        p = rng.permutation(len(digits))
        mp = dict(zip(digits, np.array(digits)[p]))
        null.append(spearman(np.array([abs(mp[i] - mp[j]) for i, j in pairs], float), de))
    null = np.array(null)
    C = E[digits] - E[digits].mean(0)
    u, s, vt = np.linalg.svd(C, full_matrices=False)
    pc1 = C @ vt[0]
    line = abs(spearman(np.array(digits, float), pc1))
    return dict(rho=rho, null_mean=float(null.mean()), null_p95=float(np.quantile(null, 0.95)),
                p=float((null >= rho).mean()), pc1_share=float(s[0] ** 2 / (s ** 2).sum()), pc1_vs_value=line)
