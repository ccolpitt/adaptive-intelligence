"""Round six: pictures of lines, dots and squares to count; lower seeing rungs on the same pictures;
a counting reader; number code (the task ladder's thermometer: value v shown as v >= k for k = 1..7).

Pictures are 3 planes (red, green, blue) of 24 x 24. Background grey b; objects differ from it by a
contrast c (lighter or darker), each object with its own brightness factor, in a hue (grey, red, green, blue).
Private code (not the shared network 0.3); said so in the handoff.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

S = 24
HUES = np.array([[1, 1, 1], [1, .3, .3], [.3, 1, .3], [.3, .3, 1]], np.float32)
SHAPES = ["line", "dot", "square"]


def _shape_mask(shape, rng, orient=None, maxlen=14):
    if shape == "line":
        L = int(rng.integers(5, maxlen + 1))
        o = int(rng.integers(2)) if orient is None else orient
        return np.ones((1, L) if o == 0 else (L, 1), np.float32), o
    if shape == "dot":
        m = np.ones((3, 3), np.float32); m[[0, 0, 2, 2], [0, 2, 0, 2]] = 0.5
        return m, -1
    return np.ones((4, 4), np.float32), -1


def make_picture(rng, n_obj, shapes=("line",), orient_same=True, noise_max=0.08, contrast=(0.25, 0.7), hue=None,
                 polarity=None, bright_jitter=True, shape_same=False):
    """One picture. Returns (3,S,S), dict of labels. shapes: tuple the objects are drawn from (one per object, random).
    With shape_same all objects share the first drawn shape. Lines share one orientation when orient_same."""
    for _ in range(50):
        b = rng.uniform(0.2, 0.8)
        c = rng.uniform(*contrast)
        pol = (1 if rng.random() < 0.5 else -1) if polarity is None else polarity
        if not 0.02 <= b + pol * c <= 0.98:
            pol = -pol
            if not 0.02 <= b + pol * c <= 0.98:
                continue
        break
    h = int(rng.integers(4)) if hue is None else hue
    occ = np.zeros((S, S), bool)
    obj = np.zeros((S, S), np.float32)
    o_same = int(rng.integers(2))
    first = shapes[int(rng.integers(len(shapes)))]
    for k in range(n_obj):
        for attempt in range(60):
            sh = first if shape_same else shapes[int(rng.integers(len(shapes)))]
            m, _ = _shape_mask(sh, rng, o_same if (orient_same and sh == "line") else None,
                               maxlen=14 if n_obj <= 7 and len(shapes) == 1 else 9)
            hh, ww = m.shape
            y = int(rng.integers(0, S - hh + 1)); x = int(rng.integers(0, S - ww + 1))
            y0, y1, x0, x1 = max(0, y - 1), min(S, y + hh + 1), max(0, x - 1), min(S, x + ww + 1)
            if occ[y0:y1, x0:x1].any():
                continue
            occ[y:y + hh, x:x + ww] = True
            f = rng.uniform(0.7, 1.0) if bright_jitter else 1.0
            obj[y:y + hh, x:x + ww] = np.maximum(obj[y:y + hh, x:x + ww], m * f)
            break
        else:
            return None, None
    pic = np.full((3, S, S), b, np.float32) + pol * c * obj[None] * HUES[h][:, None, None]
    pic = pic + rng.normal(0, rng.uniform(0, noise_max), pic.shape)
    pic = np.clip(pic, 0, 1).astype(np.float32)
    lab = dict(count=n_obj, polarity=int(pol > 0), contrast=c, hue=h, shape=SHAPES.index(first) if shape_same else -1,
               bg=b)
    return pic, lab


def make_set(n, rng, counts=range(1, 8), shapes=("line",), **kw):
    X = np.zeros((n, 3, S, S), np.float32); cnt = np.zeros(n, np.int64); lab = []
    i = 0
    cl = list(counts)
    while i < n:
        k = cl[int(rng.integers(len(cl)))]
        p, l = make_picture(rng, k, shapes, **kw)
        if p is None:
            continue
        X[i] = p; cnt[i] = k; lab.append(l); i += 1
    return X, cnt, lab


def therm(v):
    """number code of the task ladder: 7 nodes, node k (1..7) is 1 when v >= k"""
    v = np.asarray(v)
    return (v[..., None] >= np.arange(1, 8)).astype(np.float32)


def decode(logits):
    return (logits > 0).sum(-1)


def norm3(x):
    """background-referenced scaling: subtract each plane's median (the background), divide by the largest deviation
    in the picture (about the contrast). Unlike a standard deviation this does not depend on how much of the picture
    the objects cover, which would leak the count."""
    n = x.shape[0]
    med = x.reshape(n, x.shape[1], -1).median(2).values[:, :, None, None]
    d = x - med
    return d / (d.abs().amax((1, 2, 3), keepdim=True) + 0.05)


class Body(nn.Module):
    """3x3 convolution at full size, one with stride 2 (a 12 by 12 map), then three dilated 3x3 convolutions
    (dilations 1, 2, 3); GroupNorm and ReLU after each; pooled by mean and max over the map. 2*ch features."""

    def __init__(self, ch=16, cin=3, c0=12):
        super().__init__()
        L = [nn.Conv2d(cin, c0, 3, padding=1), nn.BatchNorm2d(c0), nn.ReLU(),
             nn.Conv2d(c0, ch, 3, stride=2, padding=1), nn.BatchNorm2d(ch), nn.ReLU()]
        for d in (1, 2, 3):
            L += [nn.Conv2d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm2d(ch), nn.ReLU()]
        self.net = nn.Sequential(*L)
        self.ch = ch

    def forward(self, x, maps=False):
        f = self.net(norm3(x))
        if maps:
            return f
        return torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)       # (n, 2*ch)


class LocalBody(nn.Module):
    """Local counting body: four 3x3 convolutions at full size (field of view 9 pixels), BatchNorm, ReLU, then a
    summed readout (sum over the picture divided by 24), so the code is a count of local patterns."""

    def __init__(self, ch=16, cin=3):
        super().__init__()
        L, c = [], cin
        for _ in range(4):
            L += [nn.Conv2d(c, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU()]
            c = ch
        self.net = nn.Sequential(*L)
        self.ch = ch
        self.out_dim = ch

    def forward(self, x, maps=False):
        f = self.net(norm3(x))
        if maps:
            return f
        return f.sum((2, 3)) / 24.0


class CountReader(nn.Module):
    def __init__(self, ch=16, hidden=64, body=None, kind="local"):
        super().__init__()
        self.body = (LocalBody(ch) if kind == "local" else Body(ch)) if body is None else body
        din = ch if isinstance(self.body, LocalBody) else 2 * ch
        self.head = nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, 7))

    def forward(self, x):
        return self.head(self.body(x))


def fit(net, X, Y, steps, seed, loss_fn, lr=2e-3, bs=64, params=None, log_every=0, evalfn=None):
    """Adam, one-cycle learning rate, minibatches drawn with replacement across steps (without within a step)."""
    opt = torch.optim.Adam(params if params is not None else net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    g = np.random.default_rng(seed)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    trace = []
    net.train()
    for s in range(steps):
        idx = torch.from_numpy(g.choice(len(Xt), min(bs, len(Xt)), replace=False))
        loss = loss_fn(net(Xt[idx]), Yt[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log_every and evalfn and (s + 1) % log_every == 0:
            net.eval(); trace.append((s + 1, evalfn(net))); net.train()
    net.eval()
    return trace


def predict(net, X, bs=500):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(torch.from_numpy(X[i:i + bs])) for i in range(0, len(X), bs)])


def count_loss(out, y):
    return F.binary_cross_entropy_with_logits(out, y)


def count_acc(net, X, cnt):
    pred = decode(predict(net, X)).numpy()
    return float((pred == cnt).mean()), float((np.abs(pred - cnt) <= 1).mean())
