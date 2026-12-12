"""Round two. A fast trainer for layered networks (own folder; core untouched).

Blocks of nodes in order: inputs, hidden block 1, hidden block 2, ..., outputs.
Every block feeds every LATER block unless a mask removes connections. Hidden
blocks are tanh, the last block is identity (both can be changed per block),
error = half the squared difference summed over outputs and averaged over
questions: the same error and the same gradient as the core `Network`
(checked in `check_fastnet.py`). About 10 times faster than the core because
it uses one matrix product per pair of blocks. `to_core()` turns the result
into a core Network so the unchanged core evaluator can score it.
"""
from __future__ import annotations

import numpy as np

from common import Network  # noqa: F401  (also sets sys.path)


class Net:
    def __init__(self, n_in, hidden, n_out, rng, scale=0.5, masks=None, acts=None, frozen=()):
        """masks: {(i, j): 0/1 array} connections that do not exist (default: all exist).
        acts: activation per block ('in', 'tanh' or 'identity'); default tanh hidden, identity output.
        frozen: blocks whose incoming strengths and biases are not changed by training."""
        self.sizes = [n_in] + list(hidden) + [n_out]
        self.nb = len(self.sizes)
        self.W = {}
        self.mask = {}
        self.frozen = set(frozen)
        self.acts = acts or (["in"] + ["tanh"] * (self.nb - 2) + ["identity"])
        self.b = [np.zeros(s) for s in self.sizes]
        for j in range(1, self.nb):
            for i in range(j):
                m = (masks or {}).get((i, j))
                self.mask[(i, j)] = np.ones((self.sizes[i], self.sizes[j])) if m is None else np.asarray(m, float)
                self.W[(i, j)] = rng.normal(0, scale, (self.sizes[i], self.sizes[j])) * self.mask[(i, j)]

    def forward(self, x):
        acts = [x]
        for j in range(1, self.nb):
            z = self.b[j].copy() + sum(acts[i] @ self.W[(i, j)] for i in range(j))
            acts.append(np.tanh(z) if self.acts[j] == "tanh" else z)
        return acts

    def loss_grads(self, x, y):
        acts = self.forward(x)
        n = x.shape[0]
        diff = acts[-1] - y
        loss = 0.5 * (diff ** 2).sum() / n
        d = [None] * self.nb
        d[-1] = diff / n
        gW, gb = {}, [np.zeros(s) for s in self.sizes]
        for j in range(self.nb - 1, 0, -1):
            dz = d[j] * (1 - acts[j] ** 2) if self.acts[j] == "tanh" else d[j]
            gb[j] = dz.sum(0)
            for i in range(j):
                gW[(i, j)] = (acts[i].T @ dz) * self.mask[(i, j)]
                if i > 0:
                    t = dz @ self.W[(i, j)].T
                    d[i] = t if d[i] is None else d[i] + t
        return loss, gW, gb

    def ok(self, x, y):
        out = self.forward(x)[-1]
        return ((out > 0) == (y > 0)).all(1)     # per question

    predict_sign_ok = ok

    def n_params(self):
        return int(sum(m.sum() for m in self.mask.values())) + sum(b.size for b in self.b[1:])

    def n_connections(self):
        return int(sum(m.sum() for m in self.mask.values()))

    def to_core(self):
        net = Network(self.sizes[0], self.sizes[-1], hidden_squash="tanh", output_squash="identity")
        ids = [net.input_ids]
        for s in self.sizes[1:-1]:
            ids.append([net.add_node() for _ in range(s)])
        ids.append(net.output_ids)
        for j in range(1, self.nb):
            for k, nid in enumerate(ids[j]):
                net.change_bias(nid, float(self.b[j][k]))
                for i in range(j):
                    for r, sid in enumerate(ids[i]):
                        if self.mask[(i, j)][r, k]:
                            net.add_connection(sid, nid, float(self.W[(i, j)][r, k]))
        return net


def train(net, x, y, rate, steps, opt="gd", wd=0.0, check_every=50, log_every=None, beta=(0.9, 0.999),
          probes=None):
    """Full-batch training. Returns (steps_to_mastery or None, history list of
    (step, loss, share right [, probe results])). Stops the moment every question is right
    (checked every `check_every` steps). wd: pull of every connection strength toward
    zero, w <- w * (1 - rate*wd) after each step (decoupled from the Adam update).
    probes: optional dict name -> (x, y) of extra questions scored (not trained on) at each log."""
    hist = []
    m = {k: np.zeros_like(v) for k, v in net.W.items()}
    mb = [np.zeros_like(v) for v in net.b]
    v2 = {k: np.zeros_like(v) for k, v in net.W.items()}
    vb = [np.zeros_like(v) for v in net.b]
    for t in range(1, steps + 1):
        loss, gW, gb = net.loss_grads(x, y)
        if opt == "gd":
            for k in net.W:
                if k[1] not in net.frozen:
                    net.W[k] -= rate * gW[k]
            for j in range(1, net.nb):
                if j not in net.frozen:
                    net.b[j] -= rate * gb[j]
        else:
            b1, b2 = beta
            for k in net.W:
                if k[1] in net.frozen:
                    continue
                m[k] = b1 * m[k] + (1 - b1) * gW[k]
                v2[k] = b2 * v2[k] + (1 - b2) * gW[k] ** 2
                net.W[k] -= rate * (m[k] / (1 - b1 ** t)) / (np.sqrt(v2[k] / (1 - b2 ** t)) + 1e-8)
            for j in range(1, net.nb):
                if j in net.frozen:
                    continue
                mb[j] = b1 * mb[j] + (1 - b1) * gb[j]
                vb[j] = b2 * vb[j] + (1 - b2) * gb[j] ** 2
                net.b[j] -= rate * (mb[j] / (1 - b1 ** t)) / (np.sqrt(vb[j] / (1 - b2 ** t)) + 1e-8)
        if wd:
            for k in net.W:
                if k[1] not in net.frozen:
                    net.W[k] *= (1 - rate * wd)
        if t % check_every == 0:
            ok = net.ok(x, y)
            if log_every and t % log_every == 0:
                rec = (t, float(loss), float(ok.mean()))
                if probes:
                    rec = rec + tuple(float(net.ok(px, py).mean()) for px, py in probes.values())
                hist.append(rec)
            if ok.all():
                return t, hist
    return None, hist
