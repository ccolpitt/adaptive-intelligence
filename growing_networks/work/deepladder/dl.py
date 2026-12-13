"""ladder16, round seven. PRIVATE code (not network.py v0.3).

One learner for both sides of the 16-task ladder ratio.
Network: inputs (31 slots of the ladder, binary numbers) -> layer 1 (n1 neurons) -> layer 2 (n2 neurons, reads inputs and
layer 1; none when layers=1) -> one answer group per task, which reads every hidden neuron and the task's own active inputs.
A hidden neuron is a tanh neuron, or a product neuron (u.x+c)*(v.x+e) (pnet.py definition); `pf` is the share of product
neurons in each layer. Cross-entropy per answer node (mean over the task's questions and nodes), Adam, full batch.
A question is right when every answer node has the right sign.

Compute (multiply-adds, dense, same ledger on both sides): C_t = connections used by one question of task t, counting only
the inputs the task uses (a_t; constant inputs are folded into biases): layer 1: tanh a+1, product 2(a+1)+1 per neuron;
layer 2 the same with a+n1 in place of a; answer group O_t*(N+a_t+1). A training step on a set of tasks costs
3*sum(C_t*q_t) (forward plus two for backward). A test of a task costs C_t*q_t. Failed attempts count.
Memory: stored numbers = weights of the hidden layers plus the heads in use; peak during training = 3 times that (weights
plus Adam's two running averages).
"""
from __future__ import annotations
import sys, json, time
import numpy as np
import torch

sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/tasks")
from r3_climb import RUNGS, build_rung  # noqa: E402

torch.set_num_threads(1)
ORDER = list(RUNGS)
_D = {}
LAST = {}


def data():
    if not _D:
        for r in ORDER:
            X, Y, act = build_rung(r, "binary")
            _D[r] = dict(X=torch.tensor(X, dtype=torch.float32), Y=torch.tensor(Y, dtype=torch.float32),
                         tgt=torch.tensor((Y > 0).astype(np.float32)), act=torch.tensor(act.astype(np.float32)),
                         a=int(act.sum()), q=len(X), O=Y.shape[1])
    return _D


def split(N, layers):
    if isinstance(layers, (tuple, list)): return tuple(layers)
    return (N, 0) if layers == 1 else (N // 2, N - N // 2)


class Net(torch.nn.Module):
    def __init__(self, tasks, N, layers=2, pf=0.0, seed=0, direct=True, share_head=True):
        super().__init__()
        D = data(); self.tasks = list(tasks); self.layers = layers; self.direct = direct; self.share_head = share_head
        self.nin = D[self.tasks[0]]["X"].shape[1]
        self.n1, self.n2 = split(N, layers); self.N = N
        g = torch.Generator().manual_seed(seed)
        r = lambda *s, sc=0.5: torch.randn(*s, generator=g) * sc
        P = torch.nn.Parameter
        # per layer: p product neurons (listed last), the rest tanh
        pf1, pf2 = (pf if isinstance(pf, (tuple, list)) else (pf, pf)); self.p1 = int(round(pf1 * self.n1)); self.p2 = int(round(pf2 * self.n2))
        self.W1 = P(r(self.n1, self.nin)); self.b1 = P(torch.zeros(self.n1))
        self.V1 = P(r(self.p1, self.nin)); self.e1 = P(torch.zeros(self.p1))
        self.W2 = P(r(self.n2, self.nin + self.n1)); self.b2 = P(torch.zeros(self.n2))
        self.V2 = P(r(self.p2, self.nin + self.n1)); self.e2 = P(torch.zeros(self.p2))
        # B1..B4 give the same answer (a value in -4..8, 13 nodes); with share_head they use one answer group
        hk = self.hk
        self.Wo = torch.nn.ParameterDict({"k_"+hk(t): P(r(D[t]["O"], N, sc=0.3)) for t in self.tasks})
        self.Do = torch.nn.ParameterDict({"k_"+hk(t): P(r(D[t]["O"], self.nin, sc=0.1) * D[t]["act"]) for t in self.tasks})
        self.bo = torch.nn.ParameterDict({"k_"+hk(t): P(torch.zeros(D[t]["O"])) for t in self.tasks})

    def hk(self, t):
        return "Bgroup" if (self.share_head and t in ("B1", "B2", "B3", "B4")) else t

    def _layer(self, inp, W, b, V, e, p):
        z = inp @ W.T + b
        if p:
            n = W.shape[0] - p
            q = inp @ V.T + e
            return torch.cat([torch.tanh(z[:, :n]), z[:, n:] * q], 1)
        return torch.tanh(z)

    def forward(self, t):
        D = data()[t]; x = D["X"]
        h = self._layer(x, self.W1, self.b1, self.V1, self.e1, self.p1)
        if self.n2:
            h2 = self._layer(torch.cat([x, h], 1), self.W2, self.b2, self.V2, self.e2, self.p2)
            h = torch.cat([h, h2], 1)
        out = h @ self.Wo["k_"+self.hk(t)].T + self.bo["k_"+self.hk(t)]
        if self.direct:
            out = out + x @ (self.Do["k_"+self.hk(t)] * D["act"]).T
        return out

    def cost(self, t):
        """multiply-adds of one forward pass over every question of task t"""
        D = data()[t]; a = D["a"]
        c = 0
        n1a = self.n1 - self.p1; c += n1a * (a + 1) + self.p1 * (2 * (a + 1) + 1)
        k = a + self.n1
        n2a = self.n2 - self.p2; c += n2a * (k + 1) + self.p2 * (2 * (k + 1) + 1)
        c += D["O"] * (self.N + (a if self.direct else 0) + 1)
        return c * D["q"]

    def stored(self, tasks):
        D = data(); n = 0
        a = int(max(D[t]["a"] for t in self.tasks[:1])) if False else self.nin
        n += self.n1 * (a + 1) + self.p1 * (a + 1)
        n += self.n2 * (a + self.n1 + 1) + self.p2 * (a + self.n1 + 1)
        seen = set()
        for t in tasks:
            if self.hk(t) in seen: continue
            seen.add(self.hk(t))
            n += D[t]["O"] * (self.N + (D[t]["a"] if self.direct else 0) + 1)
        return n

    @torch.no_grad()
    def wrong(self, t):
        D = data()[t]
        return int((((self.forward(t) > 0) != (D["tgt"] > 0)).any(1)).sum())


def bce(net, t):
    return torch.nn.functional.binary_cross_entropy_with_logits(net(t), data()[t]["tgt"])


def fit_alone(task, N, seed, layers=2, pf=0.0, lr=0.03, cap=8000, check=10):
    net = Net([task], N, layers, pf, seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    c = net.cost(task); work = 0; ok = False; s = 0
    for s in range(1, cap + 1):
        opt.zero_grad(); bce(net, task).backward(); opt.step(); work += 3 * c
        if s % check == 0:
            work += c
            w = net.wrong(task)
            if w == 0:
                ok = True; break
            if not np.isfinite(float(bce(net, task).detach())):
                break
    return dict(task=task, N=N, layers=layers, pf=pf, lr=lr, seed=seed, ok=ok, steps=s, work=work,
                mem=net.stored([task]), peak=3 * net.stored([task]))


def fit_sequence(order, N, seed, layers=2, pf=0.0, lr=0.03, cap=8000, test_every=10, lessons="lazy", n_old=2, direct=True, share_head=True):
    """lessons: 'lazy' (only old tasks a test found slipped, worst n_old), 'every' (the n_old worst old tasks at every step,
    slipped or not), 'all' (every old task at every step), 'none' (never)."""
    net = Net(order, N, layers, pf, seed, direct, share_head); work = 0; stages = []; allok = True
    for i, t in enumerate(order):
        old = order[:i]
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        # test at the start of the stage (charged): a task may already be right
        wr = {}
        for m in order[:i + 1]:
            work += net.cost(m); wr[m] = net.wrong(m)
        acc = {m: 1 - wr[m] / data()[m]["q"] for m in order[:i + 1]}
        def pick(acc):
            slipped = sorted([m for m in old if acc[m] < 1.0], key=lambda m: acc[m])
            if lessons == "lazy": return slipped[:n_old]
            if lessons == "every": return sorted(old, key=lambda m: acc[m])[:n_old]
            if lessons == "all": return list(old)
            return []
        done = wr[t] == 0 and all(wr[m] == 0 for m in old)
        les = pick(acc); s = 0; wnew = wold = wtest = 0
        while not done and s < cap:
            s += 1
            opt.zero_grad()
            loss = bce(net, t)
            cn = 3 * net.cost(t); wnew += cn
            for m in les:
                loss = loss + bce(net, m); wold += 3 * net.cost(m)
            loss.backward(); opt.step()
            if s % test_every == 0:
                for m in order[:i + 1]:
                    wtest += net.cost(m); wr[m] = net.wrong(m)
                acc = {m: 1 - wr[m] / data()[m]["q"] for m in order[:i + 1]}
                if all(v == 0 for v in wr.values()):
                    done = True; break
                les = pick(acc)
        st = dict(task=t, steps=s, ok=bool(done), new=wnew, old=wold, test=wtest, work=wnew + wold + wtest)
        work += wnew + wold + wtest
        stages.append(st)
        if not done:
            allok = False; break
    final = {m: net.wrong(m) for m in order} if allok else None
    allok = allok and all(v == 0 for v in final.values())
    LAST["net"] = net
    return dict(order=order, N=N, layers=layers, pf=pf, lr=lr, seed=seed, lessons=lessons, ok=bool(allok), work=work + 0,
                stages=stages, steps=sum(s["steps"] for s in stages), mem=net.stored(order), peak=3 * net.stored(order))
