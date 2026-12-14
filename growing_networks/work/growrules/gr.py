"""growrules (round eleven): grow-then-remove on tasks that need several hidden neurons.

One growable network (own code, PyTorch, one thread). Neurons are 'a' (adding: tanh(w.z+b)) or 'p' (product: (u.z+c)(v.z+e)).
One hidden layer (layers=1) or two (layers=2: layer-2 neurons read the inputs and layer 1). Every neuron has a fixed slot; a slot is
switched on when the growth rule adds a neuron; connections are switched off by masks (a masked weight is held at exactly 0).
Trainer: Adam (lr 0.03), softmax cross-entropy, full batch on the training questions. A question is right when the answer with the
largest output is the right one. Everything decided by the rule (when to add, when to stop, what to remove) reads TRAINING questions only.

Compute (count of multiplications and additions, round-three convention): a training step costs 3 * (connections) * (questions in the step);
a check of all right costs 1 * (connections) * (questions). Candidate-neuron training is counted in 'grow'; removal trials in 'remove'.
Connections = every non-zero weight of switched-on neurons, one bias per switched-on adding neuron, two per product neuron, and the output weights and biases.
"""
from __future__ import annotations
import copy, os, sys, math
import numpy as np
import torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../brackets")); sys.path.insert(0, os.path.join(HERE, "../squeeze"))
import data as bdata          # imported, not changed
import sq                     # squeeze's tasks (sums and comparisons), imported, not changed

COST = {"grow": 0.0, "remove": 0.0}
PHASE = ["grow"]
LR = 0.03


def spend(x):
    COST[PHASE[0]] += x


# ------------------------------------------------------------------------------------------------ tasks
class T:
    pass


def get_task(name, seed, holdout):
    t = T(); t.name = name
    if name in ("sumdiff", "compare"):
        s = sq.make_task(name, seed)
        t.X, t.Y, t.C, t.tr, t.he = s.xflat, s.y, s.C, s.tr, s.he
        t.layers = 1; t.mode = 'argmax'
        t.emb = (10 if name == "sumdiff" else 9, 4)       # symbol vectors shared across the three slots (as in round eight)
    else:
        d = bdata.task(name)
        t.X, t.Y, t.C = d["x"], d["y"].argmax(1), d["nout"]
        x = d["x"]
        if name == "calc":
            op, b = x[:, 4:7].argmax(1), x[:, 7:11].argmax(1)
        else:
            op, b = x[:, 3:6].argmax(1), x[:, 6:9].argmax(1)
        held = op == ((b + seed % 3) % 3)
        t.he, t.tr = held.nonzero().squeeze(1), (~held).nonzero().squeeze(1)
        t.layers = 2 if name == "B2" else 1; t.mode = 'sign'; t.emb = None
    if not holdout:
        t.tr = torch.arange(len(t.X)); t.he = torch.zeros(0, dtype=torch.long)
    t.D = t.X.shape[1]
    t.Din = 3 * t.emb[1] if t.emb else t.D
    if len(t.he):
        common = torch.bincount(t.Y[t.tr], minlength=t.C).argmax()
        t.floor = float((t.Y[t.he] == common).float().mean())
    else:
        t.floor = None
    return t


# ------------------------------------------------------------------------------------------------ network
class GNet(torch.nn.Module):
    def __init__(self, D, C, kind, layers, cap, seed, emb=None):
        super().__init__()
        self.emb = emb
        self.D, self.C, self.kind, self.layers = D, C, kind, layers
        self.cap1 = cap if layers == 1 else (cap + 1) // 2
        self.cap2 = 0 if layers == 1 else cap - self.cap1
        self.gen = torch.Generator().manual_seed(seed)
        if emb:
            self.E = torch.nn.Parameter(torch.randn(emb[0], emb[1], generator=self.gen) * 0.5)
        P = lambda *s: torch.nn.Parameter(torch.zeros(*s))
        self.U1, self.V1, self.c1, self.e1 = P(self.cap1, D), P(self.cap1, D), P(self.cap1), P(self.cap1)
        self.U2, self.V2, self.c2, self.e2 = P(self.cap2, D + self.cap1), P(self.cap2, D + self.cap1), P(self.cap2), P(self.cap2)
        self.Wo, self.bo = P(C, self.cap1 + self.cap2), P(C)
        z = lambda *s: torch.zeros(*s)
        for n, sh in (("MU1", (self.cap1, D)), ("MV1", (self.cap1, D)), ("MU2", (self.cap2, D + self.cap1)),
                      ("MV2", (self.cap2, D + self.cap1)), ("MWo", (C, self.cap1 + self.cap2)),
                      ("al1", (self.cap1,)), ("al2", (self.cap2,))):
            self.register_buffer(n, z(*sh))
        self.n1 = self.n2 = 0          # slots switched on so far (never reused)

    # ---- computation
    def _layer(self, z, U, V, c, e, al):
        s = z @ U.T + c
        h = torch.tanh(s) if self.kind == "a" else s * (z @ V.T + e)
        return h * al

    def encode(self, x):
        if not self.emb:
            return x
        V = self.emb[0]
        return torch.cat([x[:, k * V:(k + 1) * V] @ self.E for k in range(3)], 1)

    def hid(self, x):
        return self.hid_e(self.encode(x))

    def hid_e(self, x):
        h1 = self._layer(x, self.U1, self.V1, self.c1, self.e1, self.al1)
        if self.cap2:
            h2 = self._layer(torch.cat([x, h1], 1), self.U2, self.V2, self.c2, self.e2, self.al2)
            return torch.cat([h1, h2], 1), h1
        return h1, h1

    def forward(self, x):
        return self.hid(x)[0] @ self.Wo.T + self.bo

    # ---- bookkeeping
    def wparams(self):
        return [(self.U1, self.MU1), (self.V1, self.MV1), (self.U2, self.MU2), (self.V2, self.MV2), (self.Wo, self.MWo)]

    def apply_masks(self):
        with torch.no_grad():
            for p, m in self.wparams():
                p.mul_(m)

    def alive_vec(self):
        return torch.cat([self.al1, self.al2])

    def nhid(self):
        return int(self.al1.sum() + self.al2.sum())

    def conns(self):
        n = float(self.MU1.sum() + self.MV1.sum() + self.MU2.sum() + self.MV2.sum() + self.MWo.sum()) + self.C
        n += self.nhid() * (2 if self.kind == "p" else 1)
        return n

    def kill(self, j):
        """Switch off hidden neuron j (index over layer 1 then layer 2)."""
        with torch.no_grad():
            if j < self.cap1:
                self.al1[j] = 0; self.MU1[j] = 0; self.MV1[j] = 0; self.U1[j] = 0; self.V1[j] = 0; self.c1[j] = 0; self.e1[j] = 0
                if self.cap2:
                    self.MU2[:, self.D + j] = 0; self.MV2[:, self.D + j] = 0; self.U2[:, self.D + j] = 0; self.V2[:, self.D + j] = 0
            else:
                k = j - self.cap1
                self.al2[k] = 0; self.MU2[k] = 0; self.MV2[k] = 0; self.U2[k] = 0; self.V2[k] = 0; self.c2[k] = 0; self.e2[k] = 0
            self.MWo[:, j] = 0; self.Wo[:, j] = 0

    def refresh(self):
        """A neuron with no outgoing connection, or none incoming (adding) or no incoming in either factor (product), is switched off."""
        changed = True
        while changed:
            changed = False
            for j in range(self.cap1 + self.cap2):
                if j < self.cap1:
                    if not self.al1[j]: continue
                    mu, mv = self.MU1[j], self.MV1[j]
                else:
                    if not self.al2[j - self.cap1]: continue
                    mu, mv = self.MU2[j - self.cap1], self.MV2[j - self.cap1]
                dead = (self.MWo[:, j].sum() == 0) or (mu.sum() == 0 and (self.kind == "a" or mv.sum() == 0))
                if dead:
                    self.kill(j); changed = True

    def alive_list(self):
        return [j for j in range(self.cap1 + self.cap2) if self.alive_vec()[j] > 0]

    def full(self):
        return self.n1 >= self.cap1 and self.n2 >= self.cap2


# ------------------------------------------------------------------------------------------------ training
def lossf(out, y, t):
    if t.mode == "sign":
        return torch.nn.functional.binary_cross_entropy_with_logits(out, torch.nn.functional.one_hot(y, t.C).float())
    return torch.nn.functional.cross_entropy(out, y)


def rightq(out, y, t):
    if t.mode == "sign":
        return ((out > 0) == (torch.nn.functional.one_hot(y, t.C) > 0)).all(1)
    return out.argmax(1) == y


def resid(out, y, t):
    oh = torch.nn.functional.one_hot(y, t.C).float()
    return oh - (torch.sigmoid(out) if t.mode == "sign" else torch.softmax(out, 1))

def right_all(net, t, idx):
    with torch.no_grad():
        spend(net.conns() * len(idx))
        return bool(rightq(net(t.X[idx]), t.Y[idx], t).all())


def acc(net, t, idx):
    if len(idx) == 0:
        return float("nan")
    with torch.no_grad():
        return float(rightq(net(t.X[idx]), t.Y[idx], t).float().mean())


def prox(net, tau):
    with torch.no_grad():
        for p, m in net.wparams():
            if p.numel() == 0: continue
            q = torch.sign(p) * torch.clamp(p.abs() - tau, min=0)
            gone = (q == 0) & (m > 0)
            m[gone] = 0
            p.copy_(q * m)


def run_steps(net, opt, t, idx, n, pull=0.0, stop=True, check=10, wd=0.0):
    """Up to n Adam steps on questions idx; checks every `check` steps; stops at the first check where every question is right.
    Returns (steps used, all right at the last check, last loss)."""
    xs, ys = t.X[idx], t.Y[idx]
    ok = False; loss_v = None; s = 0
    cn = net.conns()
    while s < n:
        for _ in range(min(check, n - s)):
            opt.zero_grad()
            loss = lossf(net(xs), ys, t)
            if wd:
                dec = net.U1.pow(2).sum() + net.V1.pow(2).sum() + net.U2.pow(2).sum() + net.V2.pow(2).sum() + (net.E.pow(2).sum() if net.emb else 0)
                (loss + 0.5 * wd * dec).backward()
            else:
                loss.backward()
            opt.step(); net.apply_masks()
            if pull: prox(net, pull)
            s += 1
        loss_v = float(loss.detach())
        if pull:
            net.refresh(); cn = net.conns()
        spend(3 * cn * len(idx) * check)
        with torch.no_grad():
            ok = bool(rightq(net(xs), ys, t).all())
        spend(cn * len(idx))
        if ok and stop:
            break
    return s, ok, loss_v


def make_opt(net, lr=LR):
    return torch.optim.Adam([p for p in net.parameters()], lr=lr)


# ------------------------------------------------------------------------------------------------ adding a neuron
def add_neuron(net, t, start="aligned", ncand=4, rng=None):
    """Switch on one new slot. start 'aligned': candidates trained 80 steps to line up with the remaining error, best kept;
    'random': incoming strengths normal(0, 0.5), outgoing normal(0, 0.09)."""
    if net.full():
        return False
    second = net.cap2 and net.n2 < net.n1
    X, Y, tr = t.X, t.Y, t.tr
    with torch.no_grad():
        out = net(X[tr])
        x = net.encode(X[tr])
        h1 = net.hid_e(x)[1] if second else None
        z = torch.cat([x, h1], 1) if second else x
        # columns of layer 1 that are switched off are zero in z already
        R = resid(out, Y[tr], t)
        Rc = R - R.mean(0, keepdim=True)
    m = z.shape[1]
    g = net.gen
    if start == "aligned":
        nc = ncand
        Uc = torch.nn.Parameter(torch.randn(nc, m, generator=g) * 0.5); Vc = torch.nn.Parameter(torch.randn(nc, m, generator=g) * 0.5)
        cc = torch.nn.Parameter(torch.randn(nc, generator=g) * 0.3); ec = torch.nn.Parameter(torch.randn(nc, generator=g) * 0.3)
        o = torch.optim.Adam([Uc, Vc, cc, ec], lr=0.05)

        def cand_out():
            s = z @ Uc.T + cc
            return (torch.tanh(s) if net.kind == "a" else s * (z @ Vc.T + ec))      # (N, nc)
        for _ in range(80):
            o.zero_grad()
            v = cand_out(); vc = v - v.mean(0, keepdim=True)
            cov = vc.T @ Rc                                                             # (nc, C)
            corr = cov / (vc.norm(dim=0)[:, None] * Rc.norm(dim=0)[None, :] + 1e-8)
            (-corr.abs().sum()).backward(); o.step()
        spend(80 * 3 * nc * (m * (2 if net.kind == "p" else 1) + 2) * len(tr))
        with torch.no_grad():
            v = cand_out(); vc = v - v.mean(0, keepdim=True)
            cov = vc.T @ Rc
            corr = cov / (vc.norm(dim=0)[:, None] * Rc.norm(dim=0)[None, :] + 1e-8)
            b = int(corr.abs().sum(1).argmax())
            u, vv, c0, e0 = Uc[b].detach().clone(), Vc[b].detach().clone(), float(cc[b]), float(ec[b])
            outw = 0.1 * torch.sign(cov[b])
    else:
        u, vv = torch.randn(m, generator=g) * 0.5, torch.randn(m, generator=g) * 0.5
        c0 = e0 = 0.0
        outw = torch.randn(t.C, generator=g) * 0.09
    with torch.no_grad():
        if second:
            k = net.n2; net.n2 += 1; j = net.cap1 + k
            cols = torch.cat([torch.ones(net.D), net.al1])
            net.U2[k] = u * cols; net.c2[k] = c0; net.MU2[k] = cols
            if net.kind == "p":
                net.V2[k] = vv * cols; net.e2[k] = e0; net.MV2[k] = cols
            net.al2[k] = 1
        else:
            k = net.n1; net.n1 += 1; j = k
            net.U1[k] = u; net.c1[k] = c0; net.MU1[k] = 1
            if net.kind == "p":
                net.V1[k] = vv; net.e1[k] = e0; net.MV1[k] = 1
            net.al1[k] = 1
        net.Wo[:, j] = outw; net.MWo[:, j] = 1
    return True


# ------------------------------------------------------------------------------------------------ growing
def grow(net, t, wait=200, start="aligned", per_add=1, ncand=4, pull=0.0, cap_steps=8000, drop=0.01, stop_at_fit=True, wd=0.0):
    """Start from one neuron; add when the loss has not fallen by 1 percent in `wait` steps and a training question is wrong
    (and at least `wait` steps since the last addition). Stop at the first size at which every training question is right."""
    PHASE[0] = "grow"
    add_neuron(net, t, start, ncand)
    opt = make_opt(net)
    steps = 0; last = 0; hist = []; fit = None
    while steps < cap_steps:
        s, ok, lv = run_steps(net, opt, t, t.tr, 10, pull=pull, wd=wd)
        steps += s; hist.append(lv)
        if ok:
            fit = steps; break
        k = wait // 10
        if steps - last >= wait and len(hist) > k and hist[-1] > (1 - drop) * hist[-1 - k]:
            added = 0
            for _ in range(per_add):
                if add_neuron(net, t, start, ncand): added += 1
            if not added: break
            last = steps; hist = []
    return dict(fit=int(fit is not None), steps=steps, fit_step=fit), opt


def new_net(t, kind, cap, seed):
    return GNet(t.Din, t.C, kind, t.layers, cap, seed, t.emb)


def fixed_net(t, kind, n, seed, cap=None):
    """A network with n neurons present from the start (random start), for the baselines; nothing is added later."""
    net = new_net(t, kind, cap or n, seed)
    for _ in range(n):
        add_neuron(net, t, "random")
    return net


def train_fixed(net, t, max_steps=6000):
    PHASE[0] = "grow"
    opt = make_opt(net)
    s, ok, _ = run_steps(net, opt, t, t.tr, max_steps)
    return dict(fit=int(ok), steps=s), opt


# ------------------------------------------------------------------------------------------------ removing
def importance(net, t):
    out = []
    base_idx = t.tr
    with torch.no_grad():
        for j in net.alive_list():
            vec = net.al1 if j < net.cap1 else net.al2
            k = j if j < net.cap1 else j - net.cap1
            old = float(vec[k]); vec[k] = 0
            a = float(rightq(net(t.X[base_idx]), t.Y[base_idx], t).float().mean())
            vec[k] = old
            spend(net.conns() * len(base_idx))
            out.append((a, j))
    return out


def retrain(cand, t, steps, sample, rng, lr=0.01):
    """Train a copy up to `steps` steps (stopping as soon as every question it trains on is right). Returns True if every
    TRAINING question is right afterwards."""
    if steps > 0:
        if sample:
            n = max(8, int(sample * len(t.tr)))
            idx = t.tr[torch.tensor(rng.choice(len(t.tr), n, replace=False))]
        else:
            idx = t.tr
        run_steps(cand, make_opt(cand, lr), t, idx, steps)
    return right_all(cand, t, t.tr)


def try_edit(net, t, edit, steps, sample, rng):
    """Copy the network, apply edit, retrain if needed; return the copy if every training question is right, else None."""
    cand = copy.deepcopy(net)
    edit(cand); cand.apply_masks(); cand.refresh()
    if right_all(cand, t, t.tr):
        return cand
    if steps <= 0:
        return None
    return cand if retrain(cand, t, steps, sample, rng) else None


def remove_neurons(net, t, order="importance", steps=300, sample=None, batch=False, rng=None):
    PHASE[0] = "remove"
    rng = rng or np.random.default_rng(0)
    while True:
        al = net.alive_list()
        if len(al) <= 1:
            return net
        if order == "importance":
            lst = [j for _, j in sorted(importance(net, t))]
        elif order == "creation":
            lst = al
        else:  # outgoing: smallest largest outgoing strength first
            lst = sorted(al, key=lambda j: float(net.Wo[:, j].abs().max()))
        if not batch:
            hit = None
            for j in lst:
                c = try_edit(net, t, lambda n, j=j: n.kill(j), steps, sample, rng)
                if c is not None:
                    hit = c; break
            if hit is None:
                return net
            net = hit
        else:
            k = max(1, len(lst) // 2); hit = None
            while k >= 1 and len(lst) - k >= 1:
                grp = lst[:k]
                c = try_edit(net, t, lambda n, grp=grp: [n.kill(j) for j in grp], steps, sample, rng)
                if c is not None:
                    hit = c; break
                k //= 2
            if hit is None:
                return net
            net = hit


def conn_list(net):
    items = []
    for pi, (p, m) in enumerate(net.wparams()):
        if p.numel() == 0: continue
        idx = (m > 0).nonzero()
        for ix in idx.tolist():
            items.append((abs(float(p[tuple(ix)])), pi, tuple(ix)))
    items.sort(key=lambda a: a[0])
    return items


def cut(net, pi, ix):
    p, m = net.wparams()[pi]
    m[ix] = 0; p.data[ix] = 0


def remove_connections(net, t, steps=0, sample=None, batch=False, rng=None):
    PHASE[0] = "remove"
    rng = rng or np.random.default_rng(0)
    if not batch:
        while True:
            changed = False
            for _, pi, ix in conn_list(net):
                p, m = net.wparams()[pi]
                if m[ix] == 0: continue
                c = try_edit(net, t, lambda n, pi=pi, ix=ix: cut(n, pi, ix), steps, sample, rng)
                if c is not None:
                    net = c; changed = True
            if not changed:
                return net
    frac = 0.25
    while True:                                   # remove a fraction of the weakest at once; halve the fraction when it fails
        lst = conn_list(net)
        if not lst: return net
        k = max(1, int(frac * len(lst)))
        while k >= 1:
            grp = lst[:k]
            c = try_edit(net, t, lambda n, grp=grp: [cut(n, pi, ix) for _, pi, ix in grp], steps, sample, rng)
            if c is not None:
                net = c; break
            if k == 1:
                return net
            k //= 2


def summary(net, t, extra=None):
    r = dict(hidden=net.nhid(), conns=net.conns(), right=int(right_all(net, t, t.tr)),
             held=acc(net, t, t.he), train=acc(net, t, t.tr))
    if extra: r.update(extra)
    return r
