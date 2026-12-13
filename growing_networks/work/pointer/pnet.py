"""Own code for the `pointer` agent (round six). Private code (not the shared network 0.3); says so in the handoff.

Pointer task: k items, each a value 0..V-1 (one-hot, V inputs each), and a pointer naming one item (one-hot, k inputs).
Answer: the value of the named item (V answer nodes, one-hot, +1/-1). Every question is listed (V**k * k of them).

Network (one hidden layer, every hidden neuron reads every input; answer nodes read every hidden neuron):
  adding neuron     a = tanh(w.x + b)
  gated neuron      a = g * tanh(w.x + b),  g = tanh(wg.x[gate_cols] + bg)          (the round-five gate)
  product neuron    a = (u.x + c) * (v.x + e)                                       (true product of two weighted sums)
  restricted product the second sum reads only the gate columns (the pointer inputs).
Loss: binary cross-entropy per answer node. Question right when every answer node has the right sign.
Compute = connections used per question (round-three definition): adding neuron D+1; gated neuron D+1 + (ng+1) + 1;
  product neuron 2(D+1)+1 (restricted: (D+1)+(ng+1)+1); answer node H+1.
"""
from __future__ import annotations

from itertools import product as iproduct

import numpy as np
import torch

torch.set_num_threads(1)


# ------------------------------------------------------------------ the task
def pos_codes(k, T=3):
    """T-bit codes (+1/-1) of the positions 0..k-1."""
    return np.array([[1.0 if (j >> b) & 1 else -1.0 for b in range(T)] for j in range(k)], dtype=np.float32)


def pointer_task(k, V, code=False, T=3):
    """code=True: the pointer is given as the T-bit code (+1/-1) of the item's position instead of one-hot.
    x: (Q, k*V + k) float32; y: (Q, V) in {+1,-1}; item values (Q,k); pointer (Q,)."""
    vals = np.array(list(iproduct(range(V), repeat=k)), dtype=int)       # (V**k, k)
    n = len(vals)
    items = np.repeat(vals, k, axis=0)
    ptr = np.tile(np.arange(k), n)
    Q = len(ptr)
    npt = T if code else k
    x = np.zeros((Q, k * V + npt), dtype=np.float32)
    for j in range(k):
        x[np.arange(Q), j * V + items[:, j]] = 1
    if code:
        x[:, k * V:] = pos_codes(k, T)[ptr]
    else:
        x[np.arange(Q), k * V + ptr] = 1
    ans = items[np.arange(Q), ptr]
    y = -np.ones((Q, V), dtype=np.float32)
    y[np.arange(Q), ans] = 1
    return dict(x=torch.tensor(x), y=torch.tensor(y), items=items, ptr=ptr, ans=ans, k=k, V=V,
                D=k * V + npt, gate=list(range(k * V, k * V + npt)), nout=V)


# ------------------------------------------------------------------ the network
class Net(torch.nn.Module):
    def __init__(self, D, nout, na=0, ng=0, np_=0, gate_cols=None, restricted=False, seed=0, init=0.5):
        """na adding neurons, ng gated neurons (gate from gate_cols), np_ product neurons."""
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        r = lambda *s, sc=init: torch.randn(*s, generator=gen) * sc
        self.D, self.nout, self.na, self.ng, self.np = D, nout, na, ng, np_
        self.gate_cols = None if gate_cols is None else torch.as_tensor(list(gate_cols), dtype=torch.long)
        self.restricted = restricted
        self.Wa = torch.nn.Parameter(r(na, D)); self.ba = torch.nn.Parameter(torch.zeros(na))
        self.Wn = torch.nn.Parameter(r(ng, D)); self.bn = torch.nn.Parameter(torch.zeros(ng))
        if ng:
            self.Wg = torch.nn.Parameter(r(ng, len(self.gate_cols), sc=0.3))
            self.bg = torch.nn.Parameter(torch.full((ng,), 0.7))
        self.U = torch.nn.Parameter(r(np_, D)); self.c = torch.nn.Parameter(torch.zeros(np_))
        dv = len(self.gate_cols) if restricted else D
        self.V_ = torch.nn.Parameter(r(np_, dv)); self.e = torch.nn.Parameter(torch.ones(np_) * 0.0)
        H = na + ng + np_
        self.Wo = torch.nn.Parameter(r(nout, H, sc=0.3)); self.bo = torch.nn.Parameter(torch.zeros(nout))
        self.mask = torch.ones(H)

    @property
    def H(self):
        return self.na + self.ng + self.np

    def hidden(self, x):
        hs = []
        if self.na:
            hs.append(torch.tanh(x @ self.Wa.T + self.ba))
        if self.ng:
            g = torch.tanh(x[:, self.gate_cols] @ self.Wg.T + self.bg)
            hs.append(g * torch.tanh(x @ self.Wn.T + self.bn))
        if self.np:
            p = x @ self.U.T + self.c
            xv = x[:, self.gate_cols] if self.restricted else x
            q = xv @ self.V_.T + self.e
            hs.append(p * q)
        if not hs:
            return torch.zeros(len(x), 0)
        return torch.cat(hs, 1) * self.mask

    def forward(self, x):
        return self.hidden(x) @ self.Wo.T + self.bo

    def connections(self):
        D, no = self.D, self.nout
        ngc = 0 if self.gate_cols is None else len(self.gate_cols)
        c = self.na * (D + 1)
        c += self.ng * ((D + 1) + (ngc + 1) + 1)
        c += self.np * ((D + 1) + ((ngc if self.restricted else D) + 1) + 1)
        c += no * (self.H + 1)
        return c


def fit(net, x, y, lr=0.03, max_steps=6000, check=25, l1=0.0, train_idx=None, stop=True):
    """Adam, full batch. Returns (steps, learned_all). Success judged on the trained questions."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    if train_idx is not None:
        x, y = x[train_idx], y[train_idx]
    tgt = (y > 0).float()
    ok = False
    steps = 0
    for s in range(1, max_steps + 1):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), tgt)
        if l1:
            loss = loss + l1 * sum(p.abs().sum() for n_, p in net.named_parameters() if n_.startswith(("W", "U", "V_")))
        loss.backward()
        opt.step()
        steps = s
        if s % check == 0:
            with torch.no_grad():
                ok = bool(((net(x) > 0) == (y > 0)).all(1).all())
            if ok and stop:
                break
    return steps, ok


@torch.no_grad()
def accuracy(net, x, y, sel=None):
    if sel is not None:
        x, y = x[sel], y[sel]
    if len(x) == 0:
        return float("nan")
    return float(((net(x) > 0) == (y > 0)).all(1).float().mean())


# ------------------------------------------- exact forward and gradient of a product neuron (numpy), for the check
def product_forward(x, u, c, v, e):
    p = x @ u + c
    q = x @ v + e
    return p * q, p, q


def product_backward(x, u, c, v, e, d_out):
    """Exact gradient of L with respect to u, c, v, e, given d_out = dL/d(output) per question.
    out = p*q, p=x.u+c, q=x.v+e  ->  dL/dp = d_out*q, dL/dq = d_out*p; dL/du = x^T dL/dp, dL/dc = sum dL/dp, same for v,e."""
    _, p, q = product_forward(x, u, c, v, e)
    dp, dq = d_out * q, d_out * p
    return x.T @ dp, dp.sum(), x.T @ dq, dq.sum()


def gate_backward(x, gx, W, b, wg, bg, d_out):
    """Exact gradient of the signed gate neuron out = g*tanh(z), z=x.W+b, g=tanh(gx.wg+bg)."""
    z = x @ W + b
    s = gx @ wg + bg
    g = np.tanh(s)
    t = np.tanh(z)
    dz = d_out * g * (1 - t ** 2)
    ds = d_out * t * (1 - g ** 2)
    return x.T @ dz, dz.sum(), gx.T @ ds, ds.sum()


def grown(net, kind, seed=0, new_out_scale=0.3):
    """A copy of net (adding + product neurons only) with one more neuron of the given kind ('add' or 'prod').
    The new neuron's outgoing weights are small so the answer is not disturbed."""
    na, np_ = net.na + (kind == "add"), net.np + (kind == "prod")
    new = Net(net.D, net.nout, na=na, np_=np_, seed=seed)
    with torch.no_grad():
        new.Wa[:net.na] = net.Wa; new.ba[:net.na] = net.ba
        new.U[:net.np] = net.U; new.c[:net.np] = net.c
        new.V_[:net.np] = net.V_; new.e[:net.np] = net.e
        new.bo.copy_(net.bo)
        new.Wo[:] = 0.0
        new.Wo[:, :net.na] = net.Wo[:, :net.na]
        new.Wo[:, na:na + net.np] = net.Wo[:, net.na:net.na + net.np]
        col = na - 1 if kind == "add" else na + np_ - 1
        gen = torch.Generator().manual_seed(seed + 77)
        new.Wo[:, col] = torch.randn(net.nout, generator=gen) * 0.3 * new_out_scale
    return new


def gradient_check(seed=0, eps=1e-6):
    rng = np.random.default_rng(seed)
    n, D, G = 7, 5, 3
    x = rng.normal(size=(n, D)); gx = rng.normal(size=(n, G)); t = rng.normal(size=n)
    u, v, W, wg = rng.normal(size=D), rng.normal(size=D), rng.normal(size=D), rng.normal(size=G)
    c, e, b, bg = 0.3, -0.2, 0.1, 0.4
    L = lambda o: 0.5 * np.sum((o - t) ** 2)
    out, _, _ = product_forward(x, u, c, v, e)
    gu, gc, gv, ge = product_backward(x, u, c, v, e, out - t)
    worst = 0.0

    def fd(f, a):
        a = np.array(a, dtype=float); g = np.zeros_like(a)
        for i in np.ndindex(a.shape):
            a1 = a.copy(); a1[i] += eps; a2 = a.copy(); a2[i] -= eps
            g[i] = (f(a1) - f(a2)) / (2 * eps)
        return g
    for name, an, f, a in [
        ("u", gu, lambda a: L(product_forward(x, a, c, v, e)[0]), u),
        ("c", gc, lambda a: L(product_forward(x, u, a, v, e)[0]), c),
        ("v", gv, lambda a: L(product_forward(x, u, c, a, e)[0]), v),
        ("e", ge, lambda a: L(product_forward(x, u, c, v, a)[0]), e)]:
        worst = max(worst, float(np.max(np.abs(an - fd(f, a)))))
    gate_f = lambda W_, b_, wg_, bg_: np.tanh(x @ W_ + b_) * np.tanh(gx @ wg_ + bg_)
    og = gate_f(W, b, wg, bg)
    gW, gb, gwg, gbg = gate_backward(x, gx, W, b, wg, bg, og - t)
    for name, an, f, a in [
        ("W", gW, lambda a: L(gate_f(a, b, wg, bg)), W), ("b", gb, lambda a: L(gate_f(W, a, wg, bg)), b),
        ("wg", gwg, lambda a: L(gate_f(W, b, a, bg)), wg), ("bg", gbg, lambda a: L(gate_f(W, b, wg, a)), bg)]:
        worst = max(worst, float(np.max(np.abs(an - fd(f, a)))))
    # and the torch autograd of the Net's product neuron against the same exact formulas
    xt = torch.tensor(x); net = Net(D, 1, np_=1, seed=1).double()
    with torch.no_grad():
        net.U[0] = torch.tensor(u); net.c[0] = c; net.V_[0] = torch.tensor(v); net.e[0] = e
        net.Wo[:] = 1.0; net.bo[:] = 0.0
    o = net(xt)[:, 0]
    (0.5 * ((o - torch.tensor(t)) ** 2).sum()).backward()
    worst_t = float(np.max(np.abs(net.U.grad[0].numpy() - gu)))
    return worst, worst_t
