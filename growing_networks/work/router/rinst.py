"""The gate (and every other per-task number) computed from a structured instruction, so a task never trained on gets them too.

The instruction of task t is a code vector c_t of 14 numbers (skill one-hot as +-1; then either the modulus one-hot and a thermometer of
the threshold, or the mask of the parity bits). From it, by learned linear maps:
    gate logit  L[t,h] = c_t . Wm[:,h] + bm[h]      open when L > 0 (hard; trained by straight-through)
    bias        G[t,h] = c_t . Wg[:,h]
    out weight  U[t,h] = c_t . Wu[:,h] + bu[h]
    answer bias c[t]   = c_t . wc
Cost of computing the gate and the task's numbers: once per task (not per question): 14 x H for the gate logits, and 14 per open neuron
for each of G and U, plus 14. Reported per question as that cost / 256 (it is paid once per batch of the task's questions) and also in
full ("per question, gate paid every question").
A cost on open gates: lam x mean over tasks of sigmoid(L / tau) summed over neurons (a soft count of open gates, felt by training).
"""
import math
import numpy as np
import torch
from rlib import X, Q, N_IN, PER_NEURON

torch.set_num_threads(1)


class INet:
    def __init__(self, KI, H, seed):
        g = torch.Generator().manual_seed(int(seed))
        r = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc).requires_grad_(True)
        self.H, self.KI = H, KI
        self.W1 = r(N_IN, H, sc=1 / math.sqrt(N_IN)); self.b1 = torch.zeros(H, requires_grad=True)
        self.Wm = r(KI, H, sc=0.1); self.bm = torch.full((H,), 1.0, requires_grad=True)
        self.Wg = r(KI, H, sc=0.1); self.Wu = r(KI, H, sc=1 / math.sqrt(H * KI)); self.bu = r(H, sc=1 / math.sqrt(H))
        self.wc = torch.zeros(KI, requires_grad=True)
        self.params = [self.W1, self.b1, self.Wm, self.bm, self.Wg, self.Wu, self.bu, self.wc]

    def z(self, C):
        L = C @ self.Wm + self.bm
        hard = (L > 0).float()
        sig = torch.sigmoid(L)
        M = hard + sig - sig.detach()                 # straight-through: forward hard, backward through the sigmoid
        G = C @ self.Wg; U = C @ self.Wu + self.bu; c = C @ self.wc
        a = torch.tanh((X @ self.W1 + self.b1)[None] + G[:, None, :])
        return torch.einsum("tqh,th->tq", a, M * U) + c[:, None], L, sig

    def open_count(self, C):
        with torch.no_grad():
            return ((C @ self.Wm + self.bm) > 0).sum(1).float()


def fit_inst(net, C, Y, lr=0.03, max_steps=6000, check=10, lam=0.0, warm=1000, min_steps=3000):
    opt = torch.optim.Adam(net.params, lr=lr)
    comp = 0.0
    done = False
    for step in range(1, max_steps + 1):
        z, L, sig = net.z(C)
        op = (L.detach() > 0).sum(1).float()
        rows = float((op * PER_NEURON + 1).sum()) * Q + C.shape[0] * net.KI * (net.H + 2 * 0 + 1)   # forward rows + gate logits per task
        comp += 3 * rows
        right = ((z.detach() > 0) == (Y > 0)).all(1)
        if step % check == 0:
            comp += rows
            if bool(right.all()) and step > min_steps:
                done = True
                break
        loss = torch.nn.functional.softplus(-Y * z).mean()
        if lam > 0 and step > warm:
            loss = loss + lam * (sig.sum(1) * right.float()).mean()       # felt only by tasks already right
        opt.zero_grad(); loss.backward(); opt.step()
    return dict(done=done, steps=step, compute=comp)


def evaluate(net, C, Y):
    with torch.no_grad():
        z, L, _ = net.z(C)
    acc = ((z > 0) == (Y > 0)).float().mean(1)
    return acc, (L > 0).sum(1).float()


def gate_cost_per_task(net, C):
    op = net.open_count(C)
    return net.KI * net.H + 2 * net.KI * op + net.KI        # gate logits for every neuron, then G and U only for open neurons, then c
