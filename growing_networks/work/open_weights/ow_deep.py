"""Brief item 5: the same arms, but every hidden node may read every EARLIER hidden node
(a cascade: node j reads the inputs and hidden nodes 0..j-1), as well as the inputs.

Loads a private copy of ow.py and replaces its Net, prune and freeze_after, so the arms,
schedules, stall rule and ledger are exactly those of ow001.

Freezing in a cascade: a frozen node's input cone must stay fixed too, or its output
would drift, so freezing a node also freezes every hidden node with a path to it.

Compute charged per training step: forward over all connections in use; backward over
the trainable connections (2 multiply-adds each) plus one multiply-add per hidden-to-
hidden connection to pass the error back. Memory counts the hidden-to-hidden weights.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("ow_deepbase", Path(__file__).with_name("ow.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
N_IN, XS, NQ, sigmoid = base.N_IN, base.XS, base.NQ, base.sigmoid


class DeepNet(base.Net):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.Wh = np.zeros((0, 0))

    def n_hh(self):
        return self.H * (self.H - 1) // 2

    def params(self):
        return N_IN * self.H + self.n_hh() + self.H + (self.H + N_IN + 1) * self.n_tasks

    def trainable_params(self, k):
        free = [j for j in range(self.H) if not self.frozen[j]]
        return sum(N_IN + j + 1 for j in free) + k * (self.H + N_IN + 1)

    def hidden(self, off=None):
        A = np.zeros((NQ, self.H))
        for j in range(self.H):
            A[:, j] = np.tanh(XS @ self.Wi[:, j] + A[:, :j] @ self.Wh[:j, j] + self.bi[j])
            if off == j:
                A[:, j] = 0.0
        return A

    def fwd_cost(self, k):
        return NQ * (N_IN * self.H + self.n_hh() + k * (self.H + N_IN))

    def correct(self, Y, cols):
        cols = list(cols)
        self.led.compute += self.fwd_cost(len(cols))
        z = self.logits(cols)
        return ((z > 0) == (Y[:, cols] > 0.5)).sum(0)

    def add_node(self, Y, cols, cands=8):
        if self.H >= self.cap:
            return False
        A = self.hidden()
        Ci = self.rng.normal(0, 0.8, (N_IN, cands))
        Ch = self.rng.normal(0, 0.5, (self.H, cands))
        hh = np.tanh(XS @ Ci + A @ Ch)
        R = sigmoid(self.logits(cols, A)) - Y[:, cols]
        sc = np.abs(hh.T @ R).sum(1) / (np.linalg.norm(hh, axis=0) + 1e-9)
        b = int(np.argmax(sc))
        self.led.compute += NQ * (N_IN + self.H) * cands + self.fwd_cost(len(cols)) + NQ * len(cols) * cands
        self.Wi = np.concatenate([self.Wi, Ci[:, b:b + 1]], 1)
        Wh = np.zeros((self.H + 1, self.H + 1))
        Wh[:self.H, :self.H] = self.Wh
        Wh[:self.H, self.H] = Ch[:, b]
        self.Wh = Wh
        self.bi = np.append(self.bi, 0.0)
        self.Wo = np.concatenate([self.Wo, np.zeros((1, self.T))], 0)
        self.born.append(self.next_id)
        self.next_id += 1
        self.frozen = np.append(self.frozen, False)
        self.H += 1
        self.reset_adam()
        self.led.mem(self.params() + 2 * self.trainable_params(len(cols)))
        return True

    def remove_nodes(self, idx):
        keep = np.ones(self.H, bool)
        keep[list(idx)] = False
        self.Wh = self.Wh[np.ix_(keep, keep)]
        super().remove_nodes(idx)

    def step(self, Y, cols, train_hidden=True):
        cols = list(cols)
        A = self.hidden()
        z = self.logits(cols, A)
        y = Y[:, cols]
        p = sigmoid(z)
        right = ((z > 0) == (y > 0.5)).sum(0)
        dz = (p - y) / NQ
        free = (~self.frozen) if train_hidden else np.zeros(self.H, bool)
        grads = {"Wo": A.T @ dz, "Wd": XS.T @ dz, "bo": dz.sum(0)}
        if self.H and free.any():
            dA = dz @ self.Wo[:, cols].T
            gWi = np.zeros_like(self.Wi)
            gWh = np.zeros_like(self.Wh)
            gbi = np.zeros_like(self.bi)
            for j in range(self.H - 1, -1, -1):
                dzj = dA[:, j] * (1 - A[:, j] ** 2)
                if free[j]:
                    gWi[:, j] = XS.T @ dzj
                    gWh[:j, j] = A[:, :j].T @ dzj
                    gbi[j] = dzj.sum()
                if j:
                    dA[:, :j] += np.outer(dzj, self.Wh[:j, j])
            grads["Wi"], grads["Wh"], grads["bi"] = gWi, gWh, gbi
        self.t += 1
        t, lr, b1, b2, eps = self.t, self.lr, 0.9, 0.999, 1e-8
        key = tuple(cols)
        for name, g in grads.items():
            kk = (name, key) if name in ("Wo", "Wd", "bo") else name
            m = self.m.get(kk)
            if m is None or m.shape != g.shape:
                m, v = np.zeros_like(g), np.zeros_like(g)
            else:
                v = self.v[kk]
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            self.m[kk], self.v[kk] = m, v
            d = lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
            if name == "Wo":
                self.Wo[:, cols] -= d
            elif name == "Wd":
                self.Wd[:, cols] -= d
            elif name == "bo":
                self.bo[cols] -= d
            elif name == "Wi":
                self.Wi -= d * free[None, :]
            elif name == "Wh":
                self.Wh -= d * free[None, :]
            else:
                self.bi -= d * free
        k = len(cols)
        tr = sum(N_IN + j for j in range(self.H) if free[j])
        self.led.compute += self.fwd_cost(k) + 2 * NQ * (tr + k * (self.H + N_IN)) + NQ * self.n_hh()
        self.led.steps += 1
        self.led.mem(self.params() + 2 * self.trainable_params(k))
        return right

    def ablate(self, Y, cols):
        cols = list(cols)
        yb = Y[:, cols] > 0.5
        r0 = ((self.logits(cols) > 0) == yb).sum(0)
        eff = np.zeros((self.H, len(cols)), int)
        for j in range(self.H):
            z = self.logits(cols, self.hidden(off=j))
            eff[j] = r0 - ((z > 0) == yb).sum(0)
        self.led.compute += self.fwd_cost(len(cols)) * (self.H + 1)
        return eff


def prune(net, Y, cols, protected_frozen=False):
    cols = list(cols)
    if not cols or net.H == 0:
        return
    basec = net.correct(Y, cols)
    eff = net.ablate(Y, cols).sum(1)
    ids = [net.born[int(j)] for j in np.argsort(eff, kind="stable")]
    for bid in ids:
        j = net.born.index(bid)
        saved = (net.Wi.copy(), net.Wh.copy(), net.bi.copy(), net.Wo.copy(), list(net.born), net.frozen.copy(), net.H)
        net.remove_nodes([j])
        if (net.correct(Y, cols) < basec).any():
            net.Wi, net.Wh, net.bi, net.Wo, net.born, net.frozen, net.H = saved
            net.reset_adam()


def freeze_after(net, Y, new):
    eff = net.ablate(Y, [new])[:, 0]
    for j in [int(j) for j in np.argsort(eff, kind="stable")]:
        if net.Wo[j, new] == 0:
            continue
        w = net.Wo[j, new]
        net.Wo[j, new] = 0.0
        if net.correct(Y, [new])[0] < NQ:
            net.Wo[j, new] = w
    reads = net.Wo[:, :new + 1] != 0
    need = set(j for j in range(net.H) if reads[j, new])
    stack = list(need)
    while stack:                         # the input cone of every frozen node is frozen too
        j = stack.pop()
        for i in range(j):
            if net.Wh[i, j] != 0 and i not in need:
                need.add(i)
                stack.append(i)
    for j in need:
        net.frozen[j] = True
    feeds = (net.Wh != 0)
    dead = [j for j in range(net.H) if not net.frozen[j] and not reads[j].any()
            and not any(feeds[j, q] and net.frozen[q] for q in range(net.H))]
    if dead:
        net.remove_nodes(dead)
    net.reset_adam()


base.Net = DeepNet
base.prune = prune
base.freeze_after = freeze_after
run = base.run
