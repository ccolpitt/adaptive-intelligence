"""Own code for the `brackets` agent (round five). Two-layer-skip network, optional signed gate.

Network: inputs x (D values, one-hot groups). Hidden layer 1 (n1 neurons) reads the inputs.
Hidden layer 2 (n2 neurons) reads the inputs AND every layer-1 neuron (hidden reads hidden).
Answer nodes read every hidden neuron. Activation function tanh. Loss: cross-entropy per answer node
(binary cross-entropy with logits; target +1 -> 1, -1 -> 0). A question is right when every answer node has the
right sign (the same criterion as the core scorer).

Multiplying connection ("signed gate"): hidden neuron k outputs g_k * tanh(pre_k), where
g_k = tanh(Wg[k] . x[gate_cols] + bg[k]) is in (-1, 1) and is computed from the chosen gate inputs only.
gate_cols=None means no gate (adding-only network).

Compute (round-three definition, dense): connections used per answered question
 = n1*(D+1) + n2*(D+n1+1) + nout*(N+1) [+ N*(ng+1) + N for the gate: ng gate inputs, a bias, one product per neuron].
Memory = stored numbers = the same count (each connection stores one number).
"""
from __future__ import annotations

import time
import torch

torch.set_num_threads(1)


class Net(torch.nn.Module):
    def __init__(self, D, nout, n1, n2, gate_cols=None, seed=0, gate_all=False, mode='out'):
        super().__init__()
        self.mode = mode
        g = torch.Generator().manual_seed(seed)
        self.D, self.nout, self.n1, self.n2 = D, nout, n1, n2
        self.N = n1 + n2
        r = lambda *s, sc: (torch.randn(*s, generator=g) * sc)
        self.W1 = torch.nn.Parameter(r(n1, D, sc=0.5)) if n1 else None
        self.b1 = torch.nn.Parameter(torch.zeros(n1)) if n1 else None
        self.W2 = torch.nn.Parameter(r(n2, D + n1, sc=0.5)) if n2 else None
        self.b2 = torch.nn.Parameter(torch.zeros(n2)) if n2 else None
        self.Wo = torch.nn.Parameter(r(nout, self.N, sc=0.3))
        self.bo = torch.nn.Parameter(torch.zeros(nout))
        self.gate_cols = None if gate_cols is None else torch.as_tensor(list(gate_cols), dtype=torch.long)
        if self.gate_cols is not None:
            ng = len(self.gate_cols)
            self.Wg = torch.nn.Parameter(r(self.N, ng, sc=0.3))
            self.bg = torch.nn.Parameter(torch.full((self.N,), 0.7))
        self.mask = torch.ones(self.N)  # for ablations

    def hidden(self, x):
        gt = None
        if self.gate_cols is not None:
            gt = torch.tanh(x[:, self.gate_cols] @ self.Wg.T + self.bg)
        pre_g = self.mode == "pre" and gt is not None
        hs = []
        if self.n1:
            p = x @ self.W1.T + self.b1
            if pre_g: p = p * gt[:, :self.n1] * 2
            hs.append(torch.tanh(p))
        if self.n2:
            inp = torch.cat([x] + hs, 1)
            p = inp @ self.W2.T + self.b2
            if pre_g: p = p * gt[:, self.n1:] * 2
            hs.append(torch.tanh(p))
        h = torch.cat(hs, 1)
        if gt is not None and not pre_g:
            h = h * gt
        return h * self.mask

    def forward(self, x):
        return self.hidden(x) @ self.Wo.T + self.bo

    def connections(self):
        D, n1, n2, N = self.D, self.n1, self.n2, self.N
        c = n1 * (D + 1) + n2 * (D + n1 + 1) + self.nout * (N + 1)
        if self.gate_cols is not None:
            c += N * (len(self.gate_cols) + 1) + N
        return c


def split(N):
    n1 = N // 2
    return n1, N - n1


def fit(net, x, y, lr=0.01, max_steps=6000, check=25, wd_gate=0.0, mixed=None, train_mask=None, stop=True):
    """Adam full-batch. y in {+1,-1}. Returns (steps, learned_all, work_forward_backward).
    train_mask: boolean tensor of questions used for training (others held back). Success is judged on trained questions.
    wd_gate: L1 penalty on gate weights."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    tgt = (y > 0).float()
    tm = torch.ones(len(x), dtype=torch.bool) if train_mask is None else train_mask
    xt, tt, yt = x[tm], tgt[tm], y[tm]
    steps = 0
    ok = False
    for s in range(1, max_steps + 1):
        opt.zero_grad()
        out = net(xt)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, tt)
        if wd_gate and net.gate_cols is not None:
            loss = loss + wd_gate * net.Wg.abs().sum()
        loss.backward()
        opt.step()
        steps = s
        if s % check == 0:
            with torch.no_grad():
                ok = bool(((net(xt) > 0) == (yt > 0)).all(1).all())
            if ok and stop:
                break
    return steps, ok


@torch.no_grad()
def accuracy(net, x, y, sel=None):
    """Fraction of questions with every answer node right."""
    if sel is not None:
        x, y = x[sel], y[sel]
    if len(x) == 0:
        return float("nan")
    return float(((net(x) > 0) == (y > 0)).all(1).float().mean())
