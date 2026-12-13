"""parts (round nine): ONE growth rule with a menu of parts, scored on work and (optionally) on a checking slice of training questions.
Private code (torch, one thread). Imports task builders from work/squeeze/sq.py and layouts from work/brackets, work/pointer (unchanged).

Menu:  add    tanh(w.z + b)                                   z = the inputs (language tasks: the shared symbol vectors, 3 slots x 4 numbers)
       prod   (u.z + c)(v.z + e)
       gate   tanh(w.(z*g) + b), g_i exactly 0 or 1 (straight-through), a cost on open gates (coefficient GATE_COST)
       group  softmax group: score_j = (Wq query) . K_j over the task's item slots j, content = sum_j share_j * slot_j  (outputs = slot width)
              (offered only on tasks that declare slots: the task says which inputs are items and which are the query)
Layers: a part may be placed in layer 1 (reads the inputs) or layer 2 (reads the inputs and the layer-1 outputs that existed when it was made).
Rule:   start with no part. Train (Adam, lr 0.03, cross-entropy, weight decay on first-layer weights). When the training loss has not fallen
        1 percent in WAIT steps and some training question is wrong, TRIAL every (kind, layer) on the menu: copy the network, add the part with
        small output weights, train TRIAL steps, score it, keep the best. Stop at the first network that gets every training question right.
Score:  'work':  (training-loss fall) / (work of the trial)      work of a trial = TRIAL x training questions x connections of the candidate
        'slice': (training-loss fall + loss fall on the slice) / (work of the trial)    the slice = questions taken out of training, never the test ones
Bill:   steps x training questions x connections for every training step, trials of every candidate (kept or not) included.
"""
from __future__ import annotations
import os, sys, copy, math, time
import numpy as np
import torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(HERE, "../squeeze"))
sys.path.insert(0, os.path.join(HERE, "../brackets"))
import sq  # make_task, baselines (squeeze's code, imported unchanged)
import data as bdata

LR, WD, WAIT, TRIAL, MAXSTEPS, MAXPARTS, GATE_COST = 0.03, 0.01, 200, 150, 9000, 12, 0.01
EMB_D = 4


# ----------------------------------------------------------------------------------------------- tasks
class PT:  # a task for this agent
    pass


def shape_colour(seed):
    """Shape (8 classes, 3 inputs of +1/-1) and colour (8, 3 inputs). Colour c is shown only with shapes c..c+3 (mod 8): 32 questions.
    A random third (11) is held back for testing; every shape and colour still appears in training. Answer: the shape."""
    rng = np.random.default_rng(seed * 7 + 5)
    qs = [(s, c) for c in range(8) for s in [(c + j) % 8 for j in range(4)]]
    while True:
        p = rng.permutation(len(qs)); he = np.sort(p[:11]); tr = np.sort(p[11:])
        if len({qs[i][0] for i in tr}) == 8 and len({qs[i][1] for i in tr}) == 8:
            break
    bits = lambda v: [1.0 if (v >> b) & 1 else -1.0 for b in range(3)]
    x = torch.tensor([bits(s) + bits(c) for s, c in qs], dtype=torch.float32)
    t = sq.Task(); t.name = "shapecolour"; t.emb = None; t.x = x; t.xflat = x; t.D = 6; t.C = 8
    t.y = torch.tensor([s for s, c in qs]); t.tr, t.he = torch.tensor(tr), torch.tensor(he)
    t.baselines = sq.baselines(t)
    return t


def bracket(name):
    d = bdata.task(name)
    t = sq.Task(); t.name = name; t.emb = None; t.x = d["x"]; t.xflat = d["x"]; t.D = d["D"]; t.C = d["nout"]
    t.y = d["y"].argmax(1); t.tr = torch.arange(len(t.y)); t.he = torch.arange(0)
    return t


def make(name, seed):
    if name == "shapecolour":
        t = shape_colour(seed)
    elif name in ("B2", "B3"):
        t = bracket(name)
    else:
        t = sq.make_task(name, seed)
    # slot layout for the group (None: not on the menu)
    if t.emb:
        t.slots = ("emb", [0, 2], 1)
    elif name == "calc":
        t.slots = ("cols", [[0, 1, 2, 3], [7, 8, 9, 10]], [4, 5, 6])
    elif name == "pointer":
        t.slots = ("cols", [[3 * j, 3 * j + 1, 3 * j + 2] for j in range(4)], [12, 13, 14, 15])
    else:
        t.slots = None
    return t


def split_slice(t, frac, seed):
    """Training questions minus a random slice of them (never touching the held-back ones)."""
    if frac <= 0:
        return t.tr, t.tr[:0]
    g = torch.Generator().manual_seed(seed * 31 + 7)
    p = torch.randperm(len(t.tr), generator=g)
    k = max(1, int(round(frac * len(t.tr))))
    return t.tr[torch.sort(p[k:]).values], t.tr[torch.sort(p[:k]).values]


# ----------------------------------------------------------------------------------------------- parts
def R(g, *s, sc=0.5):
    return torch.randn(*s, generator=g) * sc


class Add(torch.nn.Module):
    kind = "add"
    def __init__(s, nin, g, **k):
        super().__init__(); s.nin = nin; s.n_out = 1
        s.w = torch.nn.Parameter(R(g, nin)); s.b = torch.nn.Parameter(torch.zeros(()))
    def forward(s, z, sl, q): return torch.tanh(z @ s.w + s.b).unsqueeze(1)
    def conns(s): return s.nin + 1
    def decayed(s): return [s.w]
    def extra_loss(s): return 0.0


class Prod(torch.nn.Module):
    kind = "prod"
    def __init__(s, nin, g, **k):
        super().__init__(); s.nin = nin; s.n_out = 1
        s.u = torch.nn.Parameter(R(g, nin)); s.v = torch.nn.Parameter(R(g, nin))
        s.c = torch.nn.Parameter(torch.zeros(())); s.e = torch.nn.Parameter(torch.zeros(()))
    def forward(s, z, sl, q): return ((z @ s.u + s.c) * (z @ s.v + s.e)).unsqueeze(1)
    def conns(s): return 2 * (s.nin + 1) + 1
    def decayed(s): return [s.u, s.v]
    def extra_loss(s): return 0.0


class Gate(torch.nn.Module):
    kind = "gate"
    def __init__(s, nin, g, **k):
        super().__init__(); s.nin = nin; s.n_out = 1
        s.w = torch.nn.Parameter(R(g, nin)); s.b = torch.nn.Parameter(torch.zeros(()))
        s.s = torch.nn.Parameter(torch.full((nin,), 2.0))
    def gate(s):
        soft = torch.sigmoid(s.s); hard = (s.s > 0).float()
        return hard + soft - soft.detach()
    def forward(s, z, sl, q): return torch.tanh((z * s.gate()) @ s.w + s.b).unsqueeze(1)
    def conns(s): return int((s.s > 0).sum()) + 1
    def decayed(s): return [s.w]
    def extra_loss(s): return GATE_COST * torch.sigmoid(s.s).sum()


class Group(torch.nn.Module):
    kind = "group"
    def __init__(s, nin, g, k=None, w=None, qd=None, d=2, **kw):
        super().__init__(); s.k, s.w, s.qd, s.d = k, w, qd, d; s.n_out = w; s.nin = 0
        s.Wq = torch.nn.Parameter(R(g, d, qd)); s.K = torch.nn.Parameter(R(g, k, d))
    def forward(s, z, sl, q):
        sc = (q @ s.Wq.T) @ s.K.T                     # (n,k)
        sh = torch.softmax(sc, 1)
        return (sh.unsqueeze(2) * sl).sum(1)          # (n,w)
    def conns(s): return s.qd * s.d + s.k * s.d + s.k + s.k * s.w
    def decayed(s): return [s.Wq, s.K]
    def extra_loss(s): return 0.0


KINDS = {"add": Add, "prod": Prod, "gate": Gate, "group": Group}


# ----------------------------------------------------------------------------------------------- the network
class Net(torch.nn.Module):
    def __init__(s, t, seed):
        super().__init__()
        s.t, s.seed = t, seed
        g = torch.Generator().manual_seed(seed)
        s.g = g
        s.E = torch.nn.Parameter(R(g, t.emb, EMB_D)) if t.emb else None
        s.Dz = 3 * EMB_D if t.emb else t.D
        s.parts = torch.nn.ModuleList(); s.meta = []        # meta: (layer, nprev)
        s.C = t.C
        s.Wo = torch.nn.Parameter(torch.zeros(0, t.C)); s.bo = torch.nn.Parameter(torch.zeros(t.C))
        s.n1 = 0                                             # layer-1 output count

    def rep(s, idx):
        t = s.t
        if t.emb:
            Es = s.E[t.S[idx]]                                # (n,3,d)
            z = Es.reshape(len(idx), -1)
            if t.slots:
                return z, Es[:, t.slots[1]], Es[:, t.slots[2]]
            return z, None, None
        z = t.x[idx]
        if t.slots:
            sl = torch.stack([z[:, c] for c in t.slots[1]], 1); q = z[:, t.slots[2]]
            return z, sl, q
        return z, None, None

    def H(s): return sum(p.n_out for p in s.parts)

    def forward(s, idx):
        z, sl, q = s.rep(idx)
        outs, h1 = [], []
        for p, (layer, nprev) in zip(s.parts, s.meta):
            if layer == 1:
                o = p(z, sl, q); h1.append(o)
            else:
                zz = torch.cat([z] + ([torch.cat(h1, 1)[:, :nprev]] if nprev else []), 1)
                o = p(zz, sl, q)
            outs.append(o)
        if not outs:
            return s.bo.expand(len(idx), -1)
        return torch.cat(outs, 1) @ s.Wo + s.bo

    def conns(s): return sum(p.conns() for p in s.parts) + s.C * (s.H() + 1)

    def add(s, kind, layer, seed):
        g = torch.Generator().manual_seed(seed)
        new = copy.deepcopy(s)
        nprev = new.n1 if layer == 2 else 0
        nin = new.Dz + nprev
        kw = {}
        if kind == "group":
            t = new.t
            if t.emb: kw = dict(k=2, w=EMB_D, qd=EMB_D)
            elif t.name == "calc": kw = dict(k=2, w=4, qd=3)
            else: kw = dict(k=4, w=3, qd=4)
        part = KINDS[kind](nin, g, **kw)
        new.parts.append(part); new.meta.append((layer, nprev))
        if layer == 1: new.n1 += part.n_out
        extra = R(g, part.n_out, new.C, sc=0.09)
        new.Wo = torch.nn.Parameter(torch.cat([new.Wo.detach().clone(), extra], 0))
        return new

    def decayed(s):
        ps = [] if s.E is None else [s.E]
        for p in s.parts: ps += p.decayed()
        return ps

    def extra(s): return sum(p.extra_loss() for p in s.parts)

    def desc(s):
        return "".join({"add": "a", "prod": "p", "gate": "g", "group": "G"}[p.kind] + ("2" if m[0] == 2 else "") for p, m in zip(s.parts, s.meta))


def ce(net, idx):
    return torch.nn.functional.cross_entropy(net(idx), net.t.y[idx])


@torch.no_grad()
def acc(net, idx):
    if len(idx) == 0: return float("nan")
    return float((net(idx).argmax(1) == net.t.y[idx]).float().mean())


def train(net, opt, fit, n, work, check=10):
    """Up to n steps. Returns (steps used, fitted). work[0] += steps x questions x connections."""
    y = net.t.y[fit]; used = 0
    for s in range(1, n + 1):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(fit), y) + 0.5 * WD * sum((p ** 2).sum() for p in net.decayed()) + net.extra()
        loss.backward(); opt.step(); used = s
        if s % check == 0:
            work[0] += check * len(fit) * net.conns()
            with torch.no_grad():
                if bool((net(fit).argmax(1) == y).all()): return used, True
    work[0] += (used % check) * len(fit) * net.conns()
    return used, False


def run(t, seed, menu, score="work", layers=1, frac=0.25, wait=WAIT, trial=TRIAL, maxsteps=MAXSTEPS, slice_idx=None, slice_in_fit=False):
    """One growth run. menu: list of kinds. score: 'work' or 'slice'. Returns a result dict."""
    if t.slots is None: menu = [m for m in menu if m != "group"]
    fit, sl = split_slice(t, frac, seed)
    if slice_idx is not None:
        keep = ~torch.isin(t.tr, slice_idx); fit, sl = t.tr[keep], t.tr[~keep]
    if slice_in_fit:   # control: the 'slice' is a random quarter of the training questions that are ALSO trained on
        fit = t.tr
    net = Net(t, seed)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    work = [0.0]; steps = 0; last = 0; losses = []; ntr = 0; chosen = []; fitted = False
    while steps < maxsteps:
        stalled = len(net.parts) == 0 or (steps - last >= wait and len(losses) > 8 and losses[-1] > 0.99 * losses[-9])
        if stalled:
            if len(net.parts) >= MAXPARTS: break
            with torch.no_grad():
                l0 = float(ce(net, fit)); s0 = float(ce(net, sl)) if len(sl) else 0.0
            cands = []
            for kind in menu:
                for layer in ([1, 2] if (layers == 2 and net.n1 > 0) else [1]):
                    cand = net.add(kind, layer, seed * 1000 + ntr * 13 + len(cands))
                    o2 = torch.optim.Adam(cand.parameters(), lr=LR); w0 = work[0]
                    u, ok = train(cand, o2, fit, trial, work); steps += u
                    with torch.no_grad():
                        l1 = float(ce(cand, fit)); s1 = float(ce(cand, sl)) if len(sl) else 0.0
                    twork = max(1.0, work[0] - w0)
                    fall = (l0 - l1) + ((s0 - s1) if score == "slice" else 0.0)
                    cands.append((fall / twork, kind, layer, cand, ok))
            ntr += 1
            fits = [c for c in cands if c[4]]
            best = max(fits or cands, key=lambda c: c[0])
            net = best[3]; chosen.append((best[1], best[2]))
            opt = torch.optim.Adam(net.parameters(), lr=LR); last = steps; losses = []
            if best[4]: fitted = True; break
            continue
        u, ok = train(net, opt, fit, 25, work); steps += u
        if ok: fitted = True; break
        with torch.no_grad(): losses.append(float(ce(net, fit)))
    if not fitted: fitted = acc(net, fit) == 1.0
    kinds = [p.kind for p in net.parts]
    return dict(fit=int(fitted), steps=steps, held=acc(net, t.he), slice=acc(net, sl), train=acc(net, fit),
                parts=net.desc(), hidden=net.H(), conns=net.conns(), work=work[0], trials=ntr,
                n_add=kinds.count("add"), n_prod=kinds.count("prod"), n_gate=kinds.count("gate"), n_group=kinds.count("group"),
                n_layer2=sum(1 for m in net.meta if m[0] == 2), has_group=int("group" in kinds), has_prod=int("prod" in kinds),
                has_gate=int("gate" in kinds), nfit=len(fit), nslice=len(sl),
                gate_open=[int((p.s > 0).sum()) for p in net.parts if p.kind == "gate"])


def pairing_slice(t, shift_extra=1):
    """A slice of a different KIND: training questions whose pairing is one step further round than the held-back pairing
    (calculator: operator == (b + shift + 1) mod 3; pointer: answer == (pointer + shift + 1) mod 3). Never a test question."""
    if t.name == "calc":
        op = t.x[:, 4:7].argmax(1); b = t.x[:, 7:11].argmax(1); i = t.he[0]
        sh = int((op[i] - b[i]) % 3); m = op == ((b + sh + shift_extra) % 3)
    elif t.name == "pointer":
        ptr = t.ptr_t if hasattr(t, "ptr_t") else torch.tensor(t.ptr); i = t.he[0]
        sh = int((t.y[i] - ptr[i]) % 3); m = t.y == ((ptr + sh + shift_extra) % 3)
    else:
        raise ValueError(t.name)
    idx = m.nonzero().squeeze(1)
    return idx[torch.isin(idx, t.tr)]
