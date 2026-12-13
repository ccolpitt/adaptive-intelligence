"""world (round nine): a tiny physical world and the small networks that learn it.
Private code (torch, one thread), written in the style of work/squeeze/sq.py. Says so in the handoff.

The world. A ball on a line of 16 positions 0..15 with a whole-number velocity -3..3.
One step of time with push a in {-1, 0, +1}:
    v1 = clip(v + a, -3, 3);  q = p + v1
    if q < 0:  q = -q,  v1 = -v1          (bounce off the left end)
    if q > 15: q = 30 - q, v1 = -v1       (bounce off the right end)
    next state = (q, v1)
The ball moves by the NEW velocity, so a push changes where it goes at once.
112 (position, velocity) states, 336 (state, push) questions. No question is noisy.

Network: one hidden layer of tanh neurons, two groups of answer neurons (next position: 16 classes, next velocity: 7
classes), cross-entropy, Adam full batch, weight decay on the first layer, grown from one neuron (add one when the loss
has stopped falling and a training question is still wrong; stop at the first size where every training question is right).
"""
from __future__ import annotations
import os, sys, math, time
import numpy as np
import torch

torch.set_num_threads(1)
P, VM = 16, 3
NV = 2 * VM + 1
LR = 0.03

# ------------------------------------------------------------------------------------------- the world
def step(p, v, a):
    v1 = max(-VM, min(VM, v + a)); q = p + v1
    if q < 0: q, v1 = -q, -v1
    elif q > P - 1: q, v1 = 2 * (P - 1) - q, -v1
    return q, v1


STATES = [(p, v) for p in range(P) for v in range(-VM, VM + 1)]
QUESTIONS = [(p, v, a) for (p, v) in STATES for a in (-1, 0, 1)]
TRUE_NEXT = {q: step(*q) for q in QUESTIONS}


def no_bounce(p, v):
    return 0 <= p + v <= P - 1


# ------------------------------------------------------------------------------------------- the codes
def encode(qs, code):
    """qs: list of (p, v, a). code: 'thermo' (ordered, +-1), 'onehot', 'number' (one node per quantity)."""
    qs = np.asarray(qs)
    p, v, a = qs[:, 0], qs[:, 1], qs[:, 2]
    n = len(qs)
    if code == "thermo":
        xp = np.where(p[:, None] > np.arange(P - 1)[None], 1.0, -1.0)
        xv = np.where((v + VM)[:, None] > np.arange(NV - 1)[None], 1.0, -1.0)
        xa = np.where((a + 1)[:, None] > np.arange(2)[None], 1.0, -1.0)
        x = np.concatenate([xp, xv, xa], 1)
    elif code == "onehot":
        x = np.zeros((n, P + NV + 3)); x[np.arange(n), p] = 1; x[np.arange(n), P + v + VM] = 1; x[np.arange(n), P + NV + a + 1] = 1
    elif code == "number":
        x = np.stack([p / (P - 1) * 2 - 1, v / VM, a * 1.0], 1)
    elif code == "pair":   # two positions one step apart: (position one step ago, position now), thermometer coded; no push
        pp = p - v
        x = np.concatenate([np.where(pp[:, None] > np.arange(P - 1)[None], 1.0, -1.0), np.where(p[:, None] > np.arange(P - 1)[None], 1.0, -1.0)], 1)
    else:
        raise ValueError(code)
    return torch.tensor(x, dtype=torch.float32)


def targets(qs):
    """The true next (position, velocity) of each question, as a whole-number array of shape (n, 2)."""
    return np.array([TRUE_NEXT[tuple(q)] for q in qs])


# ------------------------------------------------------------------------------------------- the answer code
# 'class'  one answer neuron per value (16 and 7), softmax, cross-entropy
# 'thermo' ordered: one neuron per step between values (15 and 6), each a yes/no, read by counting the yeses
# 'number' one neuron per quantity, read as a number and rounded
HEADS = {"class": (P, NV), "thermo": (P - 1, NV - 1), "number": (1, 1), "number2": (1, 1)}
# number2: the same one-number answer in larger units (position / 3, velocity as it is), so that rounding is forgiving of an error of
# 1/6 (position) and 1/2 (velocity) instead of 1/15 and 1/6, and weight decay costs relatively less


def target_tensors(T, out):
    T = np.asarray(T); pv, vv = T[:, 0], T[:, 1] + VM
    if out == "class":
        return [torch.tensor(pv, dtype=torch.long), torch.tensor(vv, dtype=torch.long)]
    if out == "thermo":
        return [torch.tensor(pv[:, None] > np.arange(P - 1)[None], dtype=torch.float32),
                torch.tensor(vv[:, None] > np.arange(NV - 1)[None], dtype=torch.float32)]
    if out == "number2":
        return [torch.tensor((pv / 3.0)[:, None], dtype=torch.float32), torch.tensor(T[:, 1:2], dtype=torch.float32)]
    return [torch.tensor((pv / (P - 1) * 2 - 1)[:, None], dtype=torch.float32), torch.tensor((T[:, 1] / VM)[:, None], dtype=torch.float32)]


def read_out(outs, out):
    """Network outputs -> whole numbers (position, velocity), shape (n, 2)."""
    if out == "class":
        return torch.stack([outs[0].argmax(1), outs[1].argmax(1) - VM], 1)
    if out == "thermo":
        return torch.stack([(outs[0] > 0).sum(1), (outs[1] > 0).sum(1) - VM], 1)
    if out == "number2":
        return torch.stack([torch.round(outs[0][:, 0] * 3.0).long(), torch.round(outs[1][:, 0]).long()], 1)
    p = torch.round((outs[0][:, 0] + 1) / 2 * (P - 1)).long(); v = torch.round(outs[1][:, 0] * VM).long()
    return torch.stack([p, v], 1)


class Net(torch.nn.Module):
    def __init__(self, D, h, out="class", skip=False, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        r = lambda *s, sc=0.5: torch.randn(*s, generator=g) * sc
        self.D, self.h, self.out, self.skip = D, h, out, skip
        self.heads = HEADS[out]; no = sum(self.heads)
        self.W = torch.nn.Parameter(r(D, h)); self.b = torch.nn.Parameter(torch.zeros(h))
        self.Wo = torch.nn.Parameter(r(h, no, sc=0.3)); self.bo = torch.nn.Parameter(torch.zeros(no))
        self.S = torch.nn.Parameter(torch.zeros(D, no)) if skip else None

    def forward(self, x):
        z = torch.tanh(x @ self.W + self.b) @ self.Wo + self.bo
        if self.skip: z = z + x @ self.S
        return list(torch.split(z, self.heads, 1))

    def conns(self):
        no = sum(self.heads)
        return self.D * self.h + self.h + self.h * no + no + (self.D * no if self.skip else 0)


def grown(old, seed):
    new = Net(old.D, old.h + 1, old.out, old.skip, seed)
    with torch.no_grad():
        new.W[:, :old.h] = old.W; new.b[:old.h] = old.b
        new.Wo[:old.h] = old.Wo; new.Wo[old.h:] *= 0.3; new.bo.copy_(old.bo)
        if old.skip: new.S.copy_(old.S)
    return new


def all_right(net, x, T):
    with torch.no_grad():
        return (read_out(net(x), net.out) == torch.as_tensor(np.asarray(T))).all(1)


def accuracy(net, x, T):
    """Share of questions with both answers right (next position and next velocity)."""
    return float(all_right(net, x, T).float().mean()) if len(x) else float("nan")


def loss_fn(net, x, ys, wd):
    outs = net(x)
    if net.out == "class": l = sum(torch.nn.functional.cross_entropy(o, y) for o, y in zip(outs, ys))
    elif net.out == "thermo": l = sum(torch.nn.functional.binary_cross_entropy_with_logits(o, y) for o, y in zip(outs, ys))
    else: l = sum(((o - y) ** 2).mean() * 4 for o, y in zip(outs, ys))
    if wd:
        l = l + 0.5 * wd * ((net.W ** 2).sum() + ((net.S ** 2).sum() if net.skip else 0))
    return l


def grow_fit(x, T, seed, out="thermo", skip=False, wd=0.003, maxh=40, cap=20000, window=100, drop=0.01, start=None, count=None, lr=LR):
    """Grow from one neuron (or continue from `start`, a network whose weights are left open) until every training question
    is right. Returns (net, dict(fit, steps, hidden, conns))."""
    net = start if start is not None else Net(x.shape[1], 1, out, skip, seed)
    ys = target_tensors(T, net.out)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps = 0; hist = []; last = 0; fit = False
    n = len(x)
    if start is not None and bool(all_right(net, x, T).all()):
        return net, dict(fit=True, steps=0, hidden=net.h, conns=net.conns())
    while steps < cap:
        for _ in range(10):
            opt.zero_grad(); l = loss_fn(net, x, ys, wd); ce = float(l.detach()); l.backward(); opt.step(); steps += 1
            if count is not None: count.macs += 3 * net.conns() * n
        hist.append(ce)
        if bool(all_right(net, x, T).all()): fit = True; break
        if steps - last >= window and len(hist) > window // 10 and hist[-1] > (1 - drop) * hist[-1 - window // 10]:
            if net.h >= maxh: break
            net = grown(net, seed * 1000 + net.h); opt = torch.optim.Adam(net.parameters(), lr=lr); last = steps; hist = []
    return net, dict(fit=fit, steps=steps, hidden=net.h, conns=net.conns())


class Count:
    """Multiply-adds spent: 3 per connection per question per training step (forward, and about twice that backward);
    1 per connection per question for a query."""
    def __init__(self): self.macs = 0.0


# ------------------------------------------------------------------------------------------- splits and baselines
def split_states(seed, frac_train=2 / 3):
    """Hold back a random third of the (position, velocity) states, every push of them."""
    rng = np.random.default_rng(seed * 7 + 1)
    k = int(round(len(STATES) * (1 - frac_train)))
    idx = rng.permutation(len(STATES)); held = set(STATES[i] for i in idx[:k])
    return held


def baselines(trq, heq, code):
    """Commonest answer, and nearest trained question (by the input code, ties share)."""
    ytr = torch.tensor(targets(trq)); yhe = torch.tensor(targets(heq))
    # commonest: most common (position, velocity) pair among trained answers
    pairs = [tuple(r) for r in ytr.tolist()]
    common = max(set(pairs), key=pairs.count)
    floor = float(np.mean([tuple(r) == common for r in yhe.tolist()]))
    xtr, xhe = encode(trq, code), encode(heq, code)
    d = torch.cdist(xhe, xtr); mn = d.min(1, keepdim=True).values; tied = d <= mn + 1e-6
    right = (ytr.unsqueeze(0) == yhe.unsqueeze(1)).all(2)
    near = float(((tied & right).sum(1).float() / tied.sum(1).float()).mean())
    return dict(commonest=floor, nearest=near)


def med(a):
    a = [x for x in a if x is not None]
    return float(np.median(a)) if a else None


def is_held(q, held):
    """A question is held back when its pushed state (position, velocity after the push, before moving) is held back.
    This way a held-back question cannot be answered by looking up its twin with no push."""
    return (q[0], max(-VM, min(VM, q[1] + q[2]))) in held


def split_questions(qs, held):
    tr = [q for q in qs if not is_held(q, held)]; he = [q for q in qs if is_held(q, held)]
    return tr, he
