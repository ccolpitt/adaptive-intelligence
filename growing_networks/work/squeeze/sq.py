"""squeeze (round eight): tasks with held-back questions, one small network class, and the ways of squeezing it.
Private code (torch, one thread). Imports task layouts from work/brackets/data.py and the group from work/pointer/attn.py (unchanged).

Tasks (each returns a Task with inputs, one answer class per question, and a train / held-back split per seed):
  sumdiff  a+b (64) and a-b with a>=b (36), digits 0..7; symbols at 3 slots with one shared vector per symbol (as in round seven); a random third held back
  compare  a<b, a=b, a>b on digits 0..7 (64); same layout; a random third held back
  calc     the calculator a op b, a,b 0..3 (48); held back: the 4 of 12 (operator, b) pairings with operator == (b+shift) mod 3 (16 questions)
  pointer  4 items of 3 values and a one-hot pointer (324); held back: questions whose answer == (pointer+shift) mod 3 (a third)
Network: one hidden layer, all answers one softmax, cross-entropy, Adam full batch (lr 0.03).
  kind 'add': tanh(w.x+b); 'prod': (u.x+c)(v.x+e). 'emb' mode: first layer is E[symbol] @ W[slot] (E shared across slots).
Work per question = nonzero connections used (first-layer weights of live neurons + one bias per live neuron (two for product)
  + output weights + output biases); 'stored' also counts the nonzero symbol vectors.
"""
from __future__ import annotations
import os, sys, json, time, math
import numpy as np
import torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../brackets"))
sys.path.insert(0, os.path.join(HERE, "../pointer"))
sys.path.insert(0, os.path.join(HERE, "../arith_language"))
import data as bdata
from pnet import pointer_task
from attn import Attn
import lang

LR = 0.03


# ----------------------------------------------------------------------------------------- tasks
class Task:
    pass


def _lang_task(rows, V, name, nans_map):
    t = Task()
    t.name = name
    t.S = torch.tensor(rows[:, :3], dtype=torch.long)
    t.y = torch.tensor([nans_map[a] for a in rows[:, 3]], dtype=torch.long)
    t.C = len(nans_map)
    t.emb = V
    t.rows = rows
    xf = np.zeros((len(rows), 3 * V), dtype=np.float32)
    for k in range(3):
        xf[np.arange(len(rows)), k * V + rows[:, k]] = 1
    t.xflat = torch.tensor(xf)
    t.D = 3 * V
    return t


def make_task(name, seed):
    """Returns a Task with .tr .he (index tensors), .baselines dict."""
    rng = np.random.default_rng(seed * 7 + 1)
    if name == "sumdiff":
        rows = np.concatenate([lang.sentences("add"), lang.sentences("sub")])
        rows = np.array([[r[0], 8 if r[1] == 10 else 9, r[2], r[3]] for r in rows])      # symbols: digits 0..7, '+' 8, '-' 9
        ans = sorted(set(rows[:, 3].tolist()))
        t = _lang_task(rows, 10, name, {a: i for i, a in enumerate(ans)})
        p = rng.permutation(len(rows)); k = int(round(len(rows) / 3))
        t.he, t.tr = torch.tensor(np.sort(p[:k])), torch.tensor(np.sort(p[k:]))
    elif name == "compare":
        rows = np.array([[a, 8, b, 0 if a < b else (1 if a == b else 2)] for a in range(8) for b in range(8)])
        t = _lang_task(rows, 9, name, {0: 0, 1: 1, 2: 2})
        p = rng.permutation(len(rows)); k = int(round(len(rows) / 3))
        t.he, t.tr = torch.tensor(np.sort(p[:k])), torch.tensor(np.sort(p[k:]))
    elif name == "calc":
        d = bdata.task("calc")
        t = Task(); t.name = name; t.emb = None
        t.x = d["x"]; t.y = d["y"].argmax(1); t.C = d["nout"]; t.D = d["D"]; t.xflat = t.x
        op = t.x[:, 4:7].argmax(1); b = t.x[:, 7:11].argmax(1)
        sh = int(rng.integers(3))
        held = op == ((b + sh) % 3)
        t.he, t.tr = held.nonzero().squeeze(1), (~held).nonzero().squeeze(1)
    elif name == "pointer":
        d = pointer_task(4, 3)
        t = Task(); t.name = name; t.emb = None
        t.x = d["x"]; t.y = torch.tensor(d["ans"], dtype=torch.long); t.C = 3; t.D = d["D"]; t.xflat = t.x
        t.ptr = d["ptr"]
        sh = int(rng.integers(3))
        held = torch.tensor(d["ans"] == ((d["ptr"] + sh) % 3))
        t.he, t.tr = held.nonzero().squeeze(1), (~held).nonzero().squeeze(1)
        t.xcode = torch.tensor(pointer_task(4, 3, code=True)["x"])
    else:
        raise ValueError(name)
    t.baselines = baselines(t)
    return t


def baselines(t):
    tr, he, y = t.tr, t.he, t.y
    common = torch.bincount(y[tr], minlength=t.C).argmax()
    floor = float((y[he] == common).float().mean())
    dist = torch.cdist(t.xflat[he], t.xflat[tr]); mn = dist.min(1, keepdim=True).values
    tied = dist <= mn + 1e-6
    right = y[tr].unsqueeze(0) == y[he].unsqueeze(1)
    near = float(((tied & right).sum(1).float() / tied.sum(1).float()).mean())
    out = dict(commonest=floor, nearest=near)
    # swapped-pair rule: for a held-back (a,op,b) whose (b,op,a) is trained, give its answer (compare: less<->greater; calc minus: not defined -> commonest)
    if t.name in ("sumdiff", "compare", "calc"):
        key = {}
        if t.name in ("sumdiff", "compare"):
            for i in tr.tolist():
                a, o, b = t.rows[i, :3]; key[(a, o, b)] = int(y[i])
            def sw(i):
                a, o, b = t.rows[i, :3]
                v = key.get((b, o, a))
                if v is None: return None
                if t.name == "compare": return {0: 2, 1: 1, 2: 0}[v]
                return v if o == 8 else None                    # subtraction: no swap rule
        else:
            xa = t.x[:, :4].argmax(1); xo = t.x[:, 4:7].argmax(1); xb = t.x[:, 7:11].argmax(1)
            for i in tr.tolist(): key[(int(xa[i]), int(xo[i]), int(xb[i]))] = int(y[i])
            def sw(i):
                a, o, b = int(xa[i]), int(xo[i]), int(xb[i])
                v = key.get((b, o, a))
                return v if (v is not None and o in (0, 2)) else None
        hit = 0.0
        for i in he.tolist():
            v = sw(i)
            hit += (v == int(y[i])) if v is not None else (int(common) == int(y[i]))
        out["swap_rule"] = hit / len(he)
    return out


# ----------------------------------------------------------------------------------------- the network
class Net(torch.nn.Module):
    def __init__(self, t, h, kind="add", seed=0, d=4):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        r = lambda *s, sc=0.5: torch.randn(*s, generator=g) * sc
        self.kind, self.h, self.C, self.emb = kind, h, t.C, t.emb
        if t.emb:
            self.E = torch.nn.Parameter(r(t.emb, d)); self.W = torch.nn.Parameter(r(3, d, h))
            self.W2 = None
        else:
            self.W = torch.nn.Parameter(r(t.D, h))
            self.W2 = torch.nn.Parameter(r(t.D, h)) if kind == "prod" else None
        self.b = torch.nn.Parameter(torch.zeros(h))
        self.b2 = torch.nn.Parameter(torch.zeros(h)) if kind == "prod" else None
        self.Wo = torch.nn.Parameter(r(h, t.C, sc=0.3)); self.bo = torch.nn.Parameter(torch.zeros(t.C))
        self.mask = {n: torch.ones_like(p) for n, p in self.named_parameters() if n in ("W", "W2", "Wo")}
        self.alive = torch.ones(h)

    def pre(self, t, idx, W, b):
        if self.emb:
            S = t.S[idx]
            return sum(self.E[S[:, k]] @ W[k] for k in range(3)) + b
        return t.x[idx] @ W + b

    def hidden(self, t, idx):
        z = self.pre(t, idx, self.W, self.b)
        if self.kind == "prod":
            z = z * self.pre(t, idx, self.W2, self.b2)
        else:
            z = torch.tanh(z)
        return z * self.alive

    def forward(self, t, idx):
        return self.hidden(t, idx) @ self.Wo + self.bo

    def decay_params(self):
        return [p for n, p in self.named_parameters() if n in ("W", "W2", "E")]

    def apply_masks(self):
        with torch.no_grad():
            for n, m in self.mask.items():
                getattr(self, n).mul_(m)

    def update_alive(self):
        out = (self.mask["Wo"] != 0).any(1).float()
        self.alive = self.alive * out

    def conns(self):
        a = self.alive
        if self.emb:
            win = int(((self.W != 0).float() * a).sum())
        else:
            win = int(((self.W != 0).float() * a).sum()) + (int(((self.W2 != 0).float() * a).sum()) if self.W2 is not None else 0)
        nb = int(a.sum()) * (2 if self.kind == "prod" else 1)
        wo = int(((self.Wo != 0).float() * a[:, None]).sum())
        return win + nb + wo + self.C

    def stored(self):
        return self.conns() + (int((self.E != 0).sum()) if self.emb else 0)

    def nlive(self):
        return int(self.alive.sum())


class Group(torch.nn.Module):
    """The softmax group from the pointer task: size = d. Wraps Attn (code-pointer layout)."""
    def __init__(self, t, d, seed=0):
        super().__init__()
        self.a = Attn(4, 3, 3, d, "softmax", seed=seed); self.h = d; self.emb = None; self.kind = "softmax"; self.alive = torch.ones(1)
        self.mask = {}

    def forward(self, t, idx):
        return self.a(t.xcode[idx])

    def decay_params(self):
        return [self.a.Wq, self.a.Wk]

    def apply_masks(self): pass

    def hidden(self, t, idx):
        return self.a.shares(t.xcode[idx])

    def conns(self): return self.a.connections()
    def stored(self): return self.a.n_params()
    def nlive(self): return self.h


def build(t, h, kind, seed):
    return Group(t, h, seed) if kind == "softmax" else Net(t, h, kind, seed)


# ----------------------------------------------------------------------------------------- training
def acc(net, t, idx):
    with torch.no_grad():
        return float((net(t, idx).argmax(1) == t.y[idx]).float().mean())


def train(net, t, max_steps, wd=0.0, act=0.0, lr=LR, check=10, stop=True, opt=None, after=None):
    """Full-batch Adam on the training questions. Returns (first step at which every training question was right or None, optimiser).
    after: list of step counts (counted from the step of mastery) at which to record held-back accuracy -> dict."""
    tr = t.tr; y = t.y[tr]
    opt = opt or torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    done = None; rec = {}; marks = sorted(after or [])
    dp = net.decay_params()
    for s in range(1, max_steps + 1):
        opt.zero_grad()
        logits = net(t, tr)
        loss = torch.nn.functional.cross_entropy(logits, y)
        if wd:
            loss = loss + 0.5 * wd * sum((p ** 2).sum() for p in dp)
        if act:
            loss = loss + act * net.hidden(t, tr).abs().sum(1).mean()
        loss.backward(); opt.step(); net.apply_masks()
        if done is not None:
            while marks and s - done >= marks[0]:
                rec[marks[0]] = (acc(net, t, t.he), acc(net, t, tr)); marks.pop(0)
        if done is not None and stop and after and not marks:
            return done, opt, rec
        if s % check == 0 and done is None:
            with torch.no_grad():
                ok = bool((net(t, tr).argmax(1) == y).all())
            if ok:
                done = s
                if stop and not marks:
                    return done, opt, rec
    return done, opt, rec


def result(net, t, steps, extra=None):
    r = dict(fit=int(steps is not None), steps=steps, held=acc(net, t, t.he), train=acc(net, t, t.tr),
             work=net.conns(), stored=net.stored(), live=net.nlive(), hidden=net.h)
    if extra: r.update(extra)
    return r


def run_plain(t, h, kind, seed, wd=0.0, act=0.0, cap=4000):
    net = build(t, h, kind, seed)
    s, _, _ = train(net, t, cap, wd=wd, act=act)
    return net, result(net, t, s)


def run_prune(t, h, kind, seed, cap=4000, ft=100, wd=0.0):
    """Train at size h until every training question is right, then remove the smallest-magnitude connections (a fifth, then a tenth,
    then a twentieth of those left) while every training question stays right after a short retrain; keep the last network that was right."""
    net, r0 = run_plain(t, h, kind, seed, wd=wd, cap=cap)
    if not r0["fit"]:
        return net, dict(r0, before_work=r0["work"], before_held=r0["held"])
    prune_net(net, t, ft)
    return net, result(net, t, 1, dict(before_work=r0["work"], before_held=r0["held"], before_stored=r0["stored"]))


def prune_net(net, t, ft=100):
    keep = lambda: ({n: p.detach().clone() for n, p in net.named_parameters()}, {n: m.clone() for n, m in net.mask.items()}, net.alive.clone())
    best = keep()
    for frac in (0.2, 0.1, 0.05):
        while True:
            names = list(net.mask)
            vals = torch.cat([getattr(net, n).detach().abs()[net.mask[n] != 0].flatten() for n in names])
            if len(vals) < 20: break
            k = max(1, int(frac * len(vals)))
            thr = torch.sort(vals).values[k - 1]
            for n in names:
                net.mask[n] = net.mask[n] * (getattr(net, n).detach().abs() > thr).float()
            net.apply_masks(); net.update_alive(); net.apply_masks()
            for n in names:                                   # a dead neuron's incoming weights go too
                if n in ("W", "W2"):
                    sh = [1] * net.mask[n].dim(); sh[-1] = -1
                    net.mask[n] = net.mask[n] * net.alive.view(sh)
            net.apply_masks()
            s, _, _ = train(net, t, ft, lr=0.01)
            if s is not None:
                best = keep()
            else:
                P, M, A = best
                with torch.no_grad():
                    for n, p in net.named_parameters(): p.copy_(P[n])
                net.mask = {n: m.clone() for n, m in M.items()}; net.alive = A.clone()
                break
    return net


def grown_net(old, t, kind, seed):
    new = build(t, old.h + 1, kind, seed)
    if kind == "softmax":
        with torch.no_grad():
            new.a.Wq[:old.h] = old.a.Wq; new.a.Wk[:old.h] = old.a.Wk; new.a.gamma.copy_(old.a.gamma); new.a.delta.copy_(old.a.delta)
            new.a.Wq[old.h:] *= 0.2; new.a.Wk[old.h:] *= 0.2
        return new
    with torch.no_grad():
        for n, p in old.named_parameters():
            q = getattr(new, n)
            if n in ("W", "W2"):
                q[..., :old.h] = p
            elif n in ("b", "b2"):
                q[:old.h] = p
            elif n == "Wo":
                q[:old.h] = p; q[old.h:] = q[old.h:] * 0.3
            else:
                q.copy_(p)
    return new


def run_grow(t, kind, seed, wd=0.0, maxh=40, cap=8000, window=200, drop=0.01):
    """Start with one neuron; when the loss has not fallen by 1% in 200 steps and some training question is wrong, add one neuron.
    Stop at the first size at which every training question is right."""
    net = build(t, 1, kind, seed)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    tr = t.tr; y = t.y[tr]
    steps = 0; hist = []; last = 0; fit = None
    dp = lambda: net.decay_params()
    while steps < cap:
        for _ in range(10):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(t, tr), y)
            ce = float(loss)
            if wd: loss = loss + 0.5 * wd * sum((p ** 2).sum() for p in dp())
            loss.backward(); opt.step(); steps += 1
        hist.append(ce)
        with torch.no_grad():
            ok = bool((net(t, tr).argmax(1) == y).all())
        if ok: fit = steps; break
        if steps - last >= window and len(hist) > window // 10 and hist[-1] > (1 - drop) * hist[-1 - window // 10]:
            if net.h >= maxh: break
            net = grown_net(net, t, kind, seed * 1000 + net.h); opt = torch.optim.Adam(net.parameters(), lr=LR)
            last = steps; hist = []
    return net, result(net, t, fit, dict(total_steps=steps))


def median(a):
    a = [x for x in a if x is not None]
    return float(np.median(a)) if a else None


def mean(a):
    a = [x for x in a if x is not None]
    return float(np.mean(a)) if a else None
