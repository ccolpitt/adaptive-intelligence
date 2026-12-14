"""kinds (round eleven): more kinds of neuron, a charge for every distinct kind used, bundles.
Private code. Imports growing_networks/work/parts/parts.py unchanged (it writes no bytecode there) and adds:

Kinds (z = the neuron's inputs; p = u.z + c, q = v.z + e are two weighted sums):
  add    tanh(w.z + b)                                            ordinary adding neuron
  prod   p * q                                                    product neuron
  gate   tanh(w.z + b) * H(u.z + c)   H = exactly 1 if the sum is above 0 else exactly 0 (straight-through gradient of a sigmoid)
         a connection from one neuron that multiplies another neuron's output by exactly 0 or 1
  mask   tanh(w.(z*g) + b), g_i exactly 0 or 1 stored per input   (parts' "gated neuron": an input-wise hard gate, cost 0.01 per open gate)
  group  softmax group over the task's item slots (parts' group)
  max    max_i (w_i z_i + b_i)                                    passes on the largest of its (rescaled) inputs
  eq     exp(-(p - q)^2)                                          1 when two of its sums are equal, near 0 when they differ ("which is larger" is an adding neuron)
  div    p / (1 + q^2)                                            one sum divided by a positive function of another
  run    sum_j (w . slot_j) + b   identity activation, the same w at every slot j      running total across the positions of the question
A bundle is a pair "a>b": kind a in layer 1 plus kind b in layer 2 (b reads the inputs and a's output), added in one step.
"""
from __future__ import annotations
import os, sys, copy
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(HERE, "../parts"))
import parts as P
from parts import R, ce, acc, split_slice, train, Net as PNet, Gate as MaskGate, Group, Add, Prod

torch.set_num_threads(1)


class NGate(torch.nn.Module):
    kind = "gate"
    def __init__(s, nin, g, **k):
        super().__init__(); s.nin = nin; s.n_out = 1
        s.w = torch.nn.Parameter(R(g, nin)); s.b = torch.nn.Parameter(torch.zeros(()))
        s.u = torch.nn.Parameter(R(g, nin, sc=0.1)); s.c = torch.nn.Parameter(torch.ones(()))
    def hard(s, z):
        a = z @ s.u + s.c; soft = torch.sigmoid(a)
        return (a > 0).float() + soft - soft.detach()
    def forward(s, z, sl, q): return (torch.tanh(z @ s.w + s.b) * s.hard(z)).unsqueeze(1)
    def conns(s): return 2 * (s.nin + 1) + 1
    def decayed(s): return [s.w, s.u]
    def extra_loss(s): return 0.0


class Max(torch.nn.Module):
    kind = "max"
    def __init__(s, nin, g, **k):
        super().__init__(); s.nin = nin; s.n_out = 1
        s.w = torch.nn.Parameter(R(g, nin)); s.b = torch.nn.Parameter(torch.zeros(nin))
    def forward(s, z, sl, q): return (z * s.w + s.b).max(1).values.unsqueeze(1)
    def conns(s): return 2 * s.nin
    def decayed(s): return [s.w]
    def extra_loss(s): return 0.0


class Eq(torch.nn.Module):
    kind = "eq"
    def __init__(s, nin, g, **k):
        super().__init__(); s.nin = nin; s.n_out = 1
        s.u = torch.nn.Parameter(R(g, nin)); s.v = torch.nn.Parameter(R(g, nin))
        s.c = torch.nn.Parameter(torch.zeros(())); s.e = torch.nn.Parameter(torch.zeros(()))
    def forward(s, z, sl, q): return torch.exp(-((z @ s.u + s.c) - (z @ s.v + s.e)) ** 2).unsqueeze(1)
    def conns(s): return 2 * (s.nin + 1) + 2
    def decayed(s): return [s.u, s.v]
    def extra_loss(s): return 0.0


class Div(torch.nn.Module):
    kind = "div"
    def __init__(s, nin, g, **k):
        super().__init__(); s.nin = nin; s.n_out = 1
        s.u = torch.nn.Parameter(R(g, nin)); s.v = torch.nn.Parameter(R(g, nin))
        s.c = torch.nn.Parameter(torch.zeros(())); s.e = torch.nn.Parameter(torch.zeros(()))
    def forward(s, z, sl, q): return ((z @ s.u + s.c) / (1 + (z @ s.v + s.e) ** 2)).unsqueeze(1)
    def conns(s): return 2 * (s.nin + 1) + 3
    def decayed(s): return [s.u, s.v]
    def extra_loss(s): return 0.0


class Run(torch.nn.Module):
    kind = "run"
    def __init__(s, nin, g, w=1, **k):
        super().__init__(); s.nin = 0; s.n_out = 1; s.w_ = w; s.rs = None
        s.w = torch.nn.Parameter(R(g, w)); s.b = torch.nn.Parameter(torch.zeros(()))
    def forward(s, z, sl, q): return ((s.rs @ s.w).sum(1) + s.b).unsqueeze(1)
    def conns(s): return s.rs_k * s.w_ + 1
    def decayed(s): return [s.w]
    def extra_loss(s): return 0.0


KINDS = {"add": Add, "prod": Prod, "gate": NGate, "mask": MaskGate, "group": Group, "max": Max, "eq": Eq, "div": Div, "run": Run}
LETTER = {"add": "a", "prod": "p", "gate": "g", "mask": "m", "group": "G", "max": "x", "eq": "e", "div": "d", "run": "r"}
ALL = list(KINDS)


# ------------------------------------------------------------------------------------------------ tasks
def _split(t, seed):
    rng = np.random.default_rng(seed * 11 + 3)
    n = len(t.y); p = rng.permutation(n); k = int(round(n / 3))
    t.he, t.tr = torch.tensor(np.sort(p[:k])), torch.tensor(np.sort(p[k:]))


def _finish(t):
    t.slots = getattr(t, "slots", None)
    t.baselines = P.sq.baselines(t)
    return t


def largest4(seed):
    rng = np.random.default_rng(4242)
    allq = np.array([(a, b, c, d) for a in range(5) for b in range(5) for c in range(5) for d in range(5)])
    q = allq[np.sort(rng.permutation(len(allq))[:240])]
    t = P.sq.Task(); t.name = "largest4"; t.emb = None
    t.x = torch.tensor(q / 2.0 - 1.0, dtype=torch.float32); t.xflat = t.x; t.D = 4; t.C = 5
    t.y = torch.tensor(q.max(1)); t.slots = None
    _split(t, seed); return _finish(t)


def count8(seed):
    allq = np.array([[1.0 if (i >> b) & 1 else -1.0 for b in range(8)] for i in range(256)], dtype=np.float32)
    t = P.sq.Task(); t.name = "count8"; t.emb = None
    t.x = torch.tensor(allq); t.xflat = t.x; t.D = 8; t.C = 9
    t.y = torch.tensor(((allq > 0).sum(1)).astype(int)); t.slots = None
    _split(t, seed); return _finish(t)


RUNSLOTS = {"largest4": [[i] for i in range(4)], "count8": [[i] for i in range(8)], "calc": [[0, 1, 2, 3], [7, 8, 9, 10]],
            "pointer": [[3 * j, 3 * j + 1, 3 * j + 2] for j in range(4)], "shapecolour": [[0, 1, 2], [3, 4, 5]]}


def make(name, seed):
    if name == "largest4": t = largest4(seed)
    elif name == "count8": t = count8(seed)
    elif name in ("B1", "B2"):
        t = P.bracket(name); t.slots = None; _split(t, seed); t.baselines = P.sq.baselines(t)
    else:
        t = P.make(name, seed)
    t.runslots = RUNSLOTS.get(name)       # None for emb tasks: they use the two digit slots; brackets: none
    return t


# ------------------------------------------------------------------------------------------------ network
class Net(PNet):
    def rs_of(s, idx):
        t = s.t
        if t.emb:
            return s.E[t.S[idx]][:, [0, 2]]
        if t.runslots:
            return torch.stack([t.x[idx][:, c] for c in t.runslots], 1)
        return None

    def forward(s, idx):
        z, sl, q = s.rep(idx)
        rs = None
        outs, h1 = [], []
        for p, (layer, nprev) in zip(s.parts, s.meta):
            if p.kind == "run":
                if rs is None: rs = s.rs_of(idx)
                p.rs = rs
            if layer == 1:
                o = p(z, sl, q); h1.append(o)
            else:
                zz = torch.cat([z] + ([torch.cat(h1, 1)[:, :nprev]] if nprev else []), 1)
                o = p(zz, sl, q)
            outs.append(o)
        if not outs: return s.bo.expand(len(idx), -1)
        return torch.cat(outs, 1) @ s.Wo + s.bo

    def add(s, kind, layer, seed):
        g = torch.Generator().manual_seed(seed)
        new = copy.deepcopy(s)
        nprev = new.n1 if layer == 2 else 0
        nin = new.Dz + nprev
        kw = {}
        t = new.t
        if kind == "group":
            if t.emb: kw = dict(k=2, w=P.EMB_D, qd=P.EMB_D)
            elif t.name == "calc": kw = dict(k=2, w=4, qd=3)
            else: kw = dict(k=4, w=3, qd=4)
        if kind == "run":
            if t.emb: kw = dict(w=P.EMB_D); k = 2
            else: kw = dict(w=len(t.runslots[0])); k = len(t.runslots)
        part = KINDS[kind](nin, g, **kw)
        if kind == "run": part.rs_k = k
        new.parts.append(part); new.meta.append((layer, nprev))
        if layer == 1: new.n1 += part.n_out
        extra = R(g, part.n_out, new.C, sc=0.09)
        new.Wo = torch.nn.Parameter(torch.cat([new.Wo.detach().clone(), extra], 0))
        return new

    def add_entry(s, entry, seed):
        if ">" in entry:
            a, b = entry.split(">")
            return s.add(a, 1, seed).add(b, 2, seed + 7)
        if entry.endswith("@2"):
            return s.add(entry[:-2], 2, seed)
        return s.add(entry, 1, seed)

    def desc(s):
        return "".join(LETTER[p.kind] + ("2" if m[0] == 2 else "") for p, m in zip(s.parts, s.meta))

    def kinds(s): return sorted({p.kind for p in s.parts})


def available(t, menu):
    out = []
    for e in menu:
        ks = e.replace("@2", "").split(">")
        ok = True
        for k in ks:
            if k == "group" and t.slots is None: ok = False
            if k == "run" and not (t.emb or t.runslots): ok = False
        if ok: out.append(e)
    return out


# ------------------------------------------------------------------------------------------------ step 3: fixed network of given composition
def fixed(t, seed, kinds, maxsteps=2500):
    net = Net(t, seed)
    for i, k in enumerate(kinds):
        net = net.add(k, 1, seed * 1000 + i)
    opt = torch.optim.Adam(net.parameters(), lr=P.LR); work = [0.0]
    used, ok = train(net, opt, t.tr, maxsteps, work)
    return dict(fit=int(ok), steps=used, held=acc(net, t.he), conns=net.conns(), work=work[0], hidden=net.H())


# ------------------------------------------------------------------------------------------------ step 4: the growth rule with a charge per kind
def grow(t, seed, menu, kappa=0.5, frac=0.1, layers=1, wait=P.WAIT, trial=P.TRIAL, maxsteps=P.MAXSTEPS):
    """Growth rule of `parts` (start from nothing; on a stall try every menu entry on a copy for `trial` steps; keep the best).
    Score of a trial = (fall in training loss + fall in loss on a slice of the training questions held out of fitting) /
    (work of the trial * (1 + kappa * [entry not yet used in this network])). kappa is the charge for a new distinct kind (or bundle)."""
    menu = available(t, menu)
    fit, sl = split_slice(t, frac, seed)
    net = Net(t, seed)
    opt = torch.optim.Adam(net.parameters(), lr=P.LR)
    work = [0.0]; steps = 0; last = 0; losses = []; ntr = 0; chosen = []; fitted = False; used = set()
    while steps < maxsteps:
        stalled = len(net.parts) == 0 or (steps - last >= wait and len(losses) > 8 and losses[-1] > 0.99 * losses[-9])
        if stalled:
            if len(net.parts) >= P.MAXPARTS: break
            with torch.no_grad():
                l0 = float(ce(net, fit)); s0 = float(ce(net, sl)) if len(sl) else 0.0
            cands = []
            for e in (menu + [m + "@2" for m in menu if ">" not in m] if (layers == 2 and net.n1 > 0) else menu):
                cand = net.add_entry(e, seed * 1000 + ntr * 13 + len(cands))
                o2 = torch.optim.Adam(cand.parameters(), lr=P.LR); w0 = work[0]
                u, ok = train(cand, o2, fit, trial, work); steps += u
                with torch.no_grad():
                    l1 = float(ce(cand, fit)); s1 = float(ce(cand, sl)) if len(sl) else 0.0
                twork = max(1.0, work[0] - w0)
                base = e.replace('@2', ''); new = 0 if base in used else 1
                sc = ((l0 - l1) + (s0 - s1)) / (twork * (1 + kappa * new))
                cands.append((sc, e, cand, ok))
            ntr += 1
            fits = [c for c in cands if c[3]]
            best = max(fits or cands, key=lambda c: c[0])
            net = best[2]; chosen.append(best[1]); used.add(best[1].replace('@2', ''))
            opt = torch.optim.Adam(net.parameters(), lr=P.LR); last = steps; losses = []
            if best[3]: fitted = True; break
            continue
        u, ok = train(net, opt, fit, 25, work); steps += u
        if ok: fitted = True; break
        with torch.no_grad(): losses.append(float(ce(net, fit)))
    if not fitted: fitted = acc(net, fit) == 1.0
    return dict(fit=int(fitted), steps=steps, held=acc(net, t.he), slice=acc(net, sl), parts=net.desc(), chosen=chosen,
                hidden=net.H(), conns=net.conns(), work=work[0], trials=ntr, kinds=net.kinds(), nkinds=len(net.kinds()),
                nentries=len(used), layer2=sum(1 for m in net.meta if m[0] == 2))


# ------------------------------------------------------------------------------------------------ finite-difference check of every kind
def gradient_check():
    torch.manual_seed(0)
    worst = {}
    class T: pass
    for k in ALL:
        t = make("largest4" if k in ("max", "run") else "calc", 0)
        t.slots = t.slots
        net = Net(t, 1).add(k, 1, 5)
        net = copy.deepcopy(net).double()
        for p in net.parameters(): p.data = p.data.double()
        for p in net.parts:
            if hasattr(p, "rs"): pass
        idx = torch.arange(20)
        net.t = t
        t.x = t.x.double()
        # random output weights so the part matters
        net.Wo.data = torch.randn_like(net.Wo) * 0.5
        loss = lambda: torch.nn.functional.cross_entropy(net(idx), t.y[idx])
        net.zero_grad(); L = loss(); L.backward()
        wm = 0.0
        for p in list(net.parts[0].parameters()):
            if p.grad is None: continue
            flat = p.data.view(-1); g = p.grad.view(-1).clone()
            for i in range(min(len(flat), 6)):
                old = flat[i].item(); eps = 1e-6
                flat[i] = old + eps; a = loss().item(); flat[i] = old - eps; b = loss().item(); flat[i] = old
                fd = (a - b) / (2 * eps)
                wm = max(wm, abs(fd - g[i].item()) / max(1.0, abs(fd)))
        worst[k] = wm
    return worst


if __name__ == "__main__":
    print(gradient_check())
