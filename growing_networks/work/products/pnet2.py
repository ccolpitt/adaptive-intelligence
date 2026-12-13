"""Own code for the `products` agent (round seven). Two hidden layers whose neurons are each adding or product.

Layer 1 (n1 neurons) reads the inputs x. Layer 2 (n2 neurons) reads the inputs and every layer-1 neuron.
Answer nodes read every hidden neuron.
  kind 'a' (adding):  tanh(w.z + b)
  kind 'p' (product): (u.z + c) * (v.z + e)        -- true product of two weighted sums, exact gradient (autograd; the
                                                      formula was checked in growing_networks/work/pointer/pnet.py)
  kind 'm' (mixed layer): half adding, half product (first half adding).
Compute (connections per question): adding neuron with m inputs: m+1. Product neuron: 2(m+1)+1. Answer node: H+1.
"""
from __future__ import annotations
import torch
torch.set_num_threads(1)


def kinds_of(spec, n):
    """spec 'a','p' or 'm' -> list of n kinds."""
    if spec == "m":
        na = n // 2
        return ["a"] * na + ["p"] * (n - na)
    return [spec] * n


class Layer(torch.nn.Module):
    def __init__(self, m, kinds, gen, init=0.5):
        super().__init__()
        self.kinds = kinds
        n = len(kinds)
        self.ia = [i for i, k in enumerate(kinds) if k == "a"]
        self.ip = [i for i, k in enumerate(kinds) if k == "p"]
        r = lambda *s: torch.randn(*s, generator=gen) * init
        self.Wa = torch.nn.Parameter(r(len(self.ia), m)); self.ba = torch.nn.Parameter(torch.zeros(len(self.ia)))
        self.U = torch.nn.Parameter(r(len(self.ip), m)); self.c = torch.nn.Parameter(torch.zeros(len(self.ip)))
        self.V = torch.nn.Parameter(r(len(self.ip), m)); self.e = torch.nn.Parameter(torch.zeros(len(self.ip)))
        self.m = m

    def forward(self, z):
        outs = []
        if self.ia:
            outs.append(torch.tanh(z @ self.Wa.T + self.ba))
        if self.ip:
            outs.append((z @ self.U.T + self.c) * (z @ self.V.T + self.e))
        return torch.cat(outs, 1) if len(outs) > 1 else outs[0]

    def connections(self):
        return len(self.ia) * (self.m + 1) + len(self.ip) * (2 * (self.m + 1) + 1)


class Net2(torch.nn.Module):
    def __init__(self, D, nout, n1, n2, s1="a", s2="a", seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.D, self.nout, self.n1, self.n2 = D, nout, n1, n2
        self.L1 = Layer(D, kinds_of(s1, n1), gen) if n1 else None
        self.L2 = Layer(D + n1, kinds_of(s2, n2), gen) if n2 else None
        H = n1 + n2
        self.Wo = torch.nn.Parameter(torch.randn(nout, H, generator=gen) * 0.3)
        self.bo = torch.nn.Parameter(torch.zeros(nout))

    @property
    def H(self):
        return self.n1 + self.n2

    def forward(self, x):
        hs = []
        if self.L1 is not None:
            hs.append(self.L1(x))
        if self.L2 is not None:
            hs.append(self.L2(torch.cat([x] + hs, 1)))
        return torch.cat(hs, 1) @ self.Wo.T + self.bo

    def connections(self):
        c = self.nout * (self.H + 1)
        if self.L1 is not None: c += self.L1.connections()
        if self.L2 is not None: c += self.L2.connections()
        return c


def fit(net, x, y, lr=0.03, max_steps=8000, check=25, train_mask=None, clip=None):
    """Adam full batch, cross-entropy per answer node. Returns (steps, learned_all). Judged on trained questions."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    if train_mask is not None:
        x, y = x[train_mask], y[train_mask]
    tgt = (y > 0).float()
    ok = False
    for s in range(1, max_steps + 1):
        opt.zero_grad()
        out = net(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, tgt)
        if not torch.isfinite(loss):
            return s, False
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
        opt.step()
        if s % check == 0:
            with torch.no_grad():
                ok = bool(((net(x) > 0) == (y > 0)).all(1).all())
            if ok:
                return s, True
    return max_steps, False


@torch.no_grad()
def accuracy(net, x, y, sel=None):
    if sel is not None:
        x, y = x[sel], y[sel]
    if len(x) == 0:
        return float("nan")
    return float(((net(x) > 0) == (y > 0)).all(1).float().mean())
