"""Hearing, round eight: sounds made by code, the hearing channel, and small readers.

Private code (torch and numpy), not the shared network 0.3.

A clip is 1.0 s at 2000 samples per second (2000 numbers, values about -1..1). The network is NOT given the raw samples.
It is given `features(clip)`: a 48 by 24 array, 48 time frames (a 50 ms Hann window every 20 ms) by 24 frequency bands
(band centres log-spaced from 120 to 900 Hz, each the size of the clip's frequency content at that centre in that
window), shown on a log (decibel-like) scale and scaled to roughly 0..1.
Why: the same tone has a different sample pattern at every start phase, so raw samples would make the reader learn phase
invariance first; band energy over time is what the ear passes on and makes loudness (height), pitch (row) and timing
(column) directly readable. Log-spaced bands make a move up in pitch a shift of the pattern.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 2000
T = 2000
WIN, HOP = 100, 40
NF = (T - WIN) // HOP + 1            # 48 frames
NB = 24
CENTRES = 120.0 * (900.0 / 120.0) ** (np.arange(NB) / (NB - 1))
_w = np.hanning(WIN).astype(np.float64)
_t = np.arange(WIN) / FS
_COS = (np.cos(2 * np.pi * CENTRES[None] * _t[:, None]) * _w[:, None]).astype(np.float32)
_SIN = (np.sin(2 * np.pi * CENTRES[None] * _t[:, None]) * _w[:, None]).astype(np.float32)
_IDX = (np.arange(NF)[:, None] * HOP + np.arange(WIN)[None]).astype(np.int64)


def features(x):
    """x: (n, T) float32 waveforms -> (n, NF, NB) float32 band energy over time, log scale."""
    fr = x[:, _IDX]                                                    # (n, NF, WIN)
    re = fr @ _COS
    im = fr @ _SIN
    mag = np.sqrt(re ** 2 + im ** 2) / 25.0                            # about the tone's amplitude
    return ((np.log10(mag + 0.003) + 2.5) / 2.5).astype(np.float32)


# ---------------------------------------------------------------- synthesis
def ramp(n, r=10):
    e = np.ones(n, np.float32)
    k = min(r, n // 2)
    e[:k] = np.linspace(0, 1, k, endpoint=False)
    e[n - k:] = np.linspace(1, 0, k, endpoint=False)
    return e


def add_tone(x, start, dur, f0, amp, f1=None, phase=None, rng=None):
    """Add a tone of dur samples starting at start to waveform x (1-D), pitch glides f0 -> f1 (default constant)."""
    n = int(dur)
    f1 = f0 if f1 is None else f1
    f = np.linspace(f0, f1, n)
    ph = (np.random.random() * 2 * np.pi) if phase is None else phase
    p = ph + 2 * np.pi * np.cumsum(f) / FS
    x[start:start + n] += (amp * ramp(n) * np.sin(p)).astype(np.float32)


def add_noise(X, rng, lo=0.005, hi=0.03):
    sd = rng.uniform(lo, hi, (len(X), 1)).astype(np.float32)
    X += (rng.normal(0, 1, X.shape).astype(np.float32) * sd)
    return X


def _logu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def clip_tone(rng, f=None, amp=None, dur=None):
    x = np.zeros(T, np.float32)
    d = int(rng.integers(400, 1600)) if dur is None else dur
    s = int(rng.integers(0, T - d + 1))
    add_tone(x, s, d, _logu(rng, 150, 750) if f is None else f, rng.uniform(0.1, 1.0) if amp is None else amp,
             phase=rng.uniform(0, 2 * np.pi))
    return x


# ---- the rungs: each returns (waveforms, labels 0/1)
def rung_data(name, n, rng):
    X = np.zeros((n, T), np.float32)
    y = rng.integers(0, 2, n)
    for i in range(n):
        if name == "sound":                       # 1 = a tone of amplitude 0.1..1 in noise, 0 = noise only
            if y[i]:
                X[i] = clip_tone(rng)
        elif name == "loud":                      # 1 = amplitude 0.55..1, 0 = amplitude 0.1..0.3
            X[i] = clip_tone(rng, amp=rng.uniform(0.55, 1.0) if y[i] else rng.uniform(0.1, 0.3))
        elif name == "high":                      # 1 = 450..750 Hz, 0 = 150..350 Hz
            X[i] = clip_tone(rng, f=rng.uniform(450, 750) if y[i] else rng.uniform(150, 350))
        elif name == "two":                       # 1 = two tones at once at least 150 Hz apart, 0 = one tone
            d = int(rng.integers(500, 1600)); s = int(rng.integers(0, T - d + 1))
            f1 = rng.uniform(150, 750)
            a = rng.uniform(0.3, 0.7)
            add_tone(X[i], s, d, f1, a, phase=rng.uniform(0, 6.28))
            if y[i]:
                for _ in range(100):
                    f2 = rng.uniform(150, 750)
                    if abs(f2 - f1) >= 150:
                        break
                add_tone(X[i], s, d, f2, a, phase=rng.uniform(0, 6.28))
        elif name == "rising":                    # 1 = glide up, 0 = glide down, by at least 150 Hz
            d = int(rng.integers(600, 1600)); s = int(rng.integers(0, T - d + 1))
            lo = rng.uniform(150, 550); hi = lo + rng.uniform(150, 750 - lo) if 750 - lo > 150 else lo + 150
            hi = min(hi, 750)
            f0, f1 = (lo, hi) if y[i] else (hi, lo)
            add_tone(X[i], s, d, f0, rng.uniform(0.3, 1.0), f1=f1, phase=rng.uniform(0, 6.28))
        else:
            raise ValueError(name)
    add_noise(X, rng)
    return X, y


RUNGS = ["sound", "loud", "high", "two", "rising"]

# ---- counting beeps
BEEP, GAP = 100, 120                 # 50 ms beep, at least 60 ms between beeps


def beeps_clip(rng, n, pitches=None):
    x = np.zeros(T, np.float32)
    need = n * BEEP + (n - 1) * GAP
    slack = T - need
    cuts = np.sort(rng.integers(0, slack + 1, n))                 # extra silence before each beep (cumulative)
    amp0 = rng.uniform(0.3, 1.0)
    for k in range(n):
        start = int(cuts[k]) + k * (BEEP + GAP)
        add_tone(x, start, BEEP, _logu(rng, 150, 750) if pitches is None else pitches[k],
                 min(1.0, amp0 * rng.uniform(0.8, 1.0)), phase=rng.uniform(0, 6.28))
    return x


def count_data(n, rng, counts=range(1, 8)):
    cl = list(counts)
    c = np.array([cl[int(rng.integers(len(cl)))] for _ in range(n)])
    X = np.stack([beeps_clip(rng, int(k)) for k in c])
    add_noise(X, rng)
    return features(X), c


# ---- fast or slow: 4 evenly spaced beeps, period by level 1 (slow) .. 7 (fast)
PERIODS_MS = [300, 245, 200, 163, 133, 109, 90]


def rate_data(n, rng, levels=range(1, 8)):
    ll = list(levels)
    lev = np.array([ll[int(rng.integers(len(ll)))] for _ in range(n)])
    X = np.zeros((n, T), np.float32)
    for i in range(n):
        P = PERIODS_MS[lev[i] - 1] * 2 * rng.uniform(0.97, 1.03)
        span = int(3 * P + 80)
        s0 = int(rng.integers(0, T - span))
        f = _logu(rng, 150, 750); a = rng.uniform(0.3, 1.0); ph = rng.uniform(0, 6.28)
        for k in range(4):
            add_tone(X[i], s0 + int(k * P), 80, f, a, phase=ph)
    add_noise(X, rng)
    return features(X), lev


# ---- tunes
NOTES = np.array([262.0, 294.0, 330.0, 392.0, 440.0])      # C D E G A


def tune_clip(rng, notes, ratio=1.0, amp=None):
    x = np.zeros(T, np.float32)
    a = rng.uniform(0.4, 1.0) if amp is None else amp
    shift = int(rng.integers(0, 200))
    for k, nt in enumerate(notes):
        d = int(rng.integers(380, 460))
        s = shift + k * 600 + int(rng.integers(0, 40))
        add_tone(x, s, d, NOTES[nt] * ratio, a * rng.uniform(0.85, 1.0), phase=rng.uniform(0, 6.28))
    return x


# ---------------------------------------------------------------- models
class Conv1(nn.Module):
    """Local counting body over time: three kernel-3 convolutions along time across the 24 bands (field 7 frames, 140 ms),
    BatchNorm, ReLU, then the sum over time divided by 10: a count of local sound events."""

    def __init__(self, ch=32, cin=NB):
        super().__init__()
        L, c = [], cin
        for _ in range(3):
            L += [nn.Conv1d(c, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU()]
            c = ch
        self.net = nn.Sequential(*L)
        self.ch = ch
        self.out_dim = ch

    def forward(self, x):                 # x: (n, NF, NB)
        f = self.net(x.transpose(1, 2))
        return f.sum(2) / 10.0


class Reader(nn.Module):
    def __init__(self, nout=1, ch=32, hidden=64, body=None):
        super().__init__()
        self.body = Conv1(ch) if body is None else body
        self.head = nn.Sequential(nn.Linear(self.body.out_dim, hidden), nn.ReLU(), nn.Linear(hidden, nout))

    def forward(self, x):
        return self.head(self.body(x))


class MLP(nn.Module):
    def __init__(self, nin=NF * NB, hidden=32, nout=1):
        super().__init__()
        self.f = nn.Sequential(nn.Flatten(), nn.Linear(nin, hidden), nn.ReLU(), nn.Linear(hidden, nout))

    def forward(self, x):
        return self.f(x)


def therm(v, k=7):
    v = np.asarray(v)
    return (v[..., None] >= np.arange(1, k + 1)).astype(np.float32)


def fit(net, X, Y, steps, seed, loss_fn, lr=3e-3, bs=64, evalfn=None, every=0, params=None):
    opt = torch.optim.Adam(params if params is not None else net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    g = np.random.default_rng(seed)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    tr = []
    net.train()
    for s in range(steps):
        idx = torch.from_numpy(g.choice(len(Xt), min(bs, len(Xt)), replace=False))
        loss = loss_fn(net(Xt[idx]), Yt[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if every and (s + 1) % every == 0:
            net.eval(); tr.append((s + 1, evalfn(net))); net.train()
    net.eval()
    return tr


def predict(net, X, bs=1000):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(torch.from_numpy(X[i:i + bs])) for i in range(0, len(X), bs)])


def bce(o, y):
    return F.binary_cross_entropy_with_logits(o.squeeze(-1), y)


def mse1(o, y):
    return F.mse_loss(o.squeeze(-1), y)


def setup(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)


class Conv1P(nn.Module):
    """Like Conv1 but pooled over time by mean and by max (for questions about the whole clip, not a count)."""

    def __init__(self, ch=16, cin=NB):
        super().__init__()
        L, c = [], cin
        for _ in range(3):
            L += [nn.Conv1d(c, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU()]
            c = ch
        self.net = nn.Sequential(*L)
        self.out_dim = 2 * ch

    def forward(self, x):
        f = self.net(x.transpose(1, 2))
        return torch.cat([f.mean(2), f.amax(2)], 1)
