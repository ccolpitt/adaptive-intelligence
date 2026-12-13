"""Round five: small exact seeing tasks (edge, edge direction, disc, disc tone), two-frame pictures
(movement), and hand-drawn digits. No outside data: everything is drawn by code here.

Patches are 12 x 12 grey-level pictures. All tasks share one convolutional body (`CropReader.body`),
read through a pooled readout (average and maximum over the patch) with a small head per task.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from perception.render import _disc, FRAME, HOLE, MINE, THEIRS, View, clean_picture, ROWS, COLS
from perception.canvas import norm_image, CropReader

P = 12  # patch side


# ---------------------------------------------------------------- patch tasks

def edge_patches(n, rng, noise=0.05):
    """12x12. Label `edge`: 1 if the patch holds a straight light-dark boundary (soft by one pixel), else 0
    (flat grey). Label `dirn` (0 vertical, 1 horizontal, 2 diagonal \\, 3 diagonal /): only for edge patches (else -1).
    The two grey levels differ by at least 0.3. The boundary passes within 3 pixels of the centre."""
    X = np.zeros((n, 1, P, P), np.float32); edge = np.zeros(n, np.int64); dirn = -np.ones(n, np.int64)
    yy, xx = np.mgrid[0:P, 0:P].astype(np.float32) + 0.5
    for i in range(n):
        a = rng.uniform(0.05, 0.95)
        if rng.random() < 0.5:
            b = a
            while abs(a - b) < 0.3:
                b = rng.uniform(0.05, 0.95)
            k = int(rng.integers(4)); off = rng.uniform(-3, 3); c = P / 2
            d = [xx - c - off, yy - c - off, ((xx - c) - (yy - c)) / 1.4142 - off, ((xx - c) + (yy - c)) / 1.4142 - off][k]
            m = np.clip(d + 0.5, 0, 1)
            X[i, 0] = a + (b - a) * m; edge[i] = 1; dirn[i] = k
        else:
            X[i, 0] = a
        X[i, 0] += rng.normal(0, rng.uniform(0, noise), (P, P))
    return np.clip(X, 0, 1), edge, dirn


def disc_patches(n, rng, noise=0.05):
    """12x12 holding one 6 pixel cell at a random place (columns 2 to 6 for its left side; two columns at the left
    edge show an empty hole as a reference level, so that brightness can be judged against it): label `disc` 1 if it holds a disc, 0 if an
    empty dark hole; label `tone` 1 if the disc is the brighter kind (0.95) and 0 if the dimmer (0.65);
    -1 where there is no disc."""
    X = np.full((n, 1, P, P), FRAME, np.float32); disc = np.zeros(n, np.int64); tone = -np.ones(n, np.int64)
    d = _disc(6)
    for i in range(n):
        oy, ox = rng.integers(0, 7), rng.integers(2, 7)
        X[i, 0, :, :2] = HOLE
        full = rng.random() < 0.5
        bright = rng.random() < 0.5
        val = (MINE if bright else THEIRS) if full else HOLE
        X[i, 0, oy:oy + 6, ox:ox + 6] = FRAME + d * (val - FRAME)
        disc[i] = int(full)
        if full:
            tone[i] = int(bright)
        X[i, 0] += rng.normal(0, rng.uniform(0, noise), (P, P))
    return np.clip(X, 0, 1), disc, tone


TASKS = ["edge", "direction", "disc", "tone"]
N_OUT = {"edge": 1, "direction": 4, "disc": 1, "tone": 1}


def make_patch_data(n, rng):
    xe, e, dr = edge_patches(n, rng)
    xd, dc, tn = disc_patches(n, rng)
    return {"edge": (xe, e), "direction": (xe, dr), "disc": (xd, dc), "tone": (xd, tn)}


class PatchHeads(nn.Module):
    def __init__(self, ch=16, hidden=32):
        super().__init__()
        self.h = nn.ModuleDict({t: nn.Sequential(nn.Linear(2 * ch, hidden), nn.ReLU(), nn.Linear(hidden, N_OUT[t]))
                                for t in TASKS})

    def forward(self, task, feat):
        z = torch.cat([feat.mean((2, 3)), feat.amax((2, 3))], 1)
        return self.h[task](z)


def patch_loss(heads, body, task, X, Y):
    feat = body(norm_image(torch.from_numpy(X)))
    out = heads(task, feat)
    y = torch.from_numpy(Y)
    ok = y >= 0
    if ok.sum() == 0:
        return out.sum() * 0, 1.0
    if task == "direction":
        return F.cross_entropy(out[ok], y[ok]), float((out[ok].argmax(1) == y[ok]).float().mean())
    return (F.binary_cross_entropy_with_logits(out[ok, 0], y[ok].float()),
            float(((out[ok, 0] > 0).long() == y[ok]).float().mean()))


def patch_accuracy(heads, body, data, tasks=TASKS):
    body.eval(); heads.eval()
    acc = {}
    with torch.no_grad():
        for t in tasks:
            X, Y = data[t]
            acc[t] = patch_loss(heads, body, t, X, Y)[1]
    body.train(); heads.train()
    return acc


# ---------------------------------------------------------------- movement pictures

def render_pair(obs1, obs2, view, rng):
    """Two frames of the same board with the same shift, independent noise. Returns (2,H,W)."""
    outs = []
    for o in (obs1, obs2):
        pic = clean_picture(o, view)
        pic = 0.5 + view.contrast * (pic - 0.5) + view.brightness
        if view.noise > 0:
            pic = pic + rng.normal(0, view.noise, pic.shape).astype(np.float32)
        outs.append(np.clip(pic, 0, 1).astype(np.float32))
    return np.stack(outs)


def make_move_pairs(n, seed, exclude=None):
    """n distinct (position, column) pairs: obs1 before the move and obs2 after it, both from the mover's
    point of view (the mover's pieces bright in both frames). Returns obs1 (n,2,6,7), obs2, col (n,)."""
    from harness.tasks.connect4 import Connect4Env
    rng = np.random.default_rng(seed)
    seen = set(exclude) if exclude else set(); o1, o2, cols = [], [], []
    while len(o1) < n:
        env = Connect4Env(); env.reset()
        stop = int(rng.integers(0, 36))
        for t in range(stop + 1):
            if env.done:
                break
            legal = env.legal_actions()
            a = int(rng.choice(legal))
            if t == stop:
                p = env.current_player
                before = env.obs(p)
                key = before.tobytes() + bytes([a])
                env.step(a)
                if key not in seen:
                    seen.add(key); o1.append(before); o2.append(env.obs(p)); cols.append(a)
                break
            env.step(a)
    return np.stack(o1), np.stack(o2), np.array(cols, np.int64)


def move_key(o1, a):
    return o1.tobytes() + bytes([int(a)])


class MoveNet(nn.Module):
    """Two frames -> which column was played. `mode`:
      stack  : the two frames as two input channels of one body
      diff   : one channel, frame2 - frame1 (standardised)
      late   : the same one-channel body applied to each frame, then the difference of the two feature maps
    A per-pixel readout gives 'a new piece is here' evidence, averaged over each of the 42 cells; the column
    probability is the sum of the cell probabilities (softmax over the 42 cells) in that column."""

    def __init__(self, mode="stack", ch=16, margin=2, body=None):
        super().__init__()
        self.mode, self.margin = mode, margin
        c_in = 2 if mode == "stack" else 1
        if body is None:
            L = []
            c = c_in
            for d in (1, 1, 2, 3):
                L += [nn.Conv2d(c, ch, 3, padding=d, dilation=d), nn.GroupNorm(4, ch), nn.ReLU()]
                c = ch
            body = nn.Sequential(*L)
        self.body = body
        self.head = nn.Sequential(nn.Conv2d(ch, 2 * ch, 1), nn.ReLU(), nn.Conv2d(2 * ch, 1, 1))

    def forward(self, x):                      # x (n,2,H,W)
        if self.mode == "stack":
            n1 = torch.cat([norm_image(x[:, :1]), norm_image(x[:, 1:])], 1)
            f = self.body(n1)
        elif self.mode == "diff":
            f = self.body(norm_image(x[:, 1:] - x[:, :1]))
        else:
            f = self.body(norm_image(x[:, 1:])) - self.body(norm_image(x[:, :1]))
        h = self.head(f)
        m = self.margin
        h = h[:, :, m:h.shape[2] - m, m:h.shape[3] - m]
        cells = F.adaptive_avg_pool2d(h, (ROWS, COLS)).flatten(1)       # (n,42)
        logp = F.log_softmax(cells, 1).reshape(-1, ROWS, COLS)
        return torch.logsumexp(logp, 1)                                  # (n,7) log probability of each column


# ---------------------------------------------------------------- digits

# 5 x 7 dot-matrix digits (rows of 5 characters)
_FONT57 = {
    0: ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    1: ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    2: ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    3: ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    4: ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    5: ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    6: ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    7: ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    8: ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    9: ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
}
# seven-segment: a b c d e f g
_SEG = {0: "abcdef", 1: "bc", 2: "abdeg", 3: "abcdg", 4: "bcfg", 5: "acdfg", 6: "acdefg", 7: "abc", 8: "abcdefg", 9: "abcdfg"}
DIG = 20  # digit patch side


def _bitmap57(d):
    return np.array([[int(c) for c in r] for r in _FONT57[d]], np.float32)


def _seg_bitmap(d, w=5, h=9, t=1):
    """seven-segment digit on a (h, w) grid with segments of thickness t"""
    g = np.zeros((h, w), np.float32); s = _SEG[d]
    mid = h // 2
    if "a" in s: g[0:t, :] = 1
    if "d" in s: g[h - t:h, :] = 1
    if "g" in s: g[mid:mid + t, :] = 1
    if "f" in s: g[0:mid + t, 0:t] = 1
    if "b" in s: g[0:mid + t, w - t:w] = 1
    if "e" in s: g[mid:h, 0:t] = 1
    if "c" in s: g[mid:h, w - t:w] = 1
    return g


def _resize(bm, th, tw):
    """nearest-neighbour then a one-pixel box blur: bitmap -> (th, tw) grey"""
    ys = (np.arange(th) * bm.shape[0] / th).astype(int); xs = (np.arange(tw) * bm.shape[1] / tw).astype(int)
    g = bm[ys][:, xs]
    k = np.pad(g, 1, mode="edge")
    return (g * 2 + k[:-2, 1:-1] + k[2:, 1:-1] + k[1:-1, :-2] + k[1:-1, 2:]) / 6.0


STYLES = ["dots", "segments", "slanted"]


def draw_digit(d, style, rng, noise=0.05, size=None, clean=False):
    """DIG x DIG grey picture of the digit d (0..9): ink 0.9 on 0.2 (or the reverse, at random), digit height
    10 to 16 pixels, width in proportion, any place inside the patch."""
    hh = int(rng.integers(10, 17)) if size is None else size
    ww = max(6, int(round(hh * (0.5 if style == "segments" else 5 / 7) * rng.uniform(0.9, 1.1))))
    ww = min(ww, DIG - 2)
    if style == "segments":
        bm = _seg_bitmap(d, 5, 9, 1)
    else:
        bm = _bitmap57(d)
    g = _resize(bm, hh, ww)
    if style == "slanted":
        out = np.zeros((hh, ww + 4), np.float32)
        for r in range(hh):
            sh = int(round((hh - 1 - r) * 4 / hh))
            out[r, sh:sh + ww] = g[r]
        g = out
    h, w = g.shape
    pic = np.zeros((DIG, DIG), np.float32)
    oy = int(rng.integers(0, DIG - h + 1)); ox = int(rng.integers(0, DIG - w + 1))
    pic[oy:oy + h, ox:ox + w] = g
    lo, hi = (0.2, 0.9) if rng.random() < 0.5 else (0.9, 0.2)
    pic = lo + (hi - lo) * pic
    if not clean:
        pic = pic + rng.normal(0, rng.uniform(0, noise), pic.shape)
    return np.clip(pic, 0, 1).astype(np.float32)


def digit_data(n, rng, styles=STYLES, noise=0.05):
    X = np.zeros((n, 1, DIG, DIG), np.float32); y = np.zeros(n, np.int64); st = np.zeros(n, np.int64)
    for i in range(n):
        d = int(rng.integers(10)); s = int(rng.integers(len(styles)))
        X[i, 0] = draw_digit(d, styles[s], rng, noise); y[i] = d; st[i] = s
    return X, y, st


class DigitReader(nn.Module):
    """digit picture (n,1,20,20) -> 10 logits. Body of the same kind as the board reader
    (four 3x3 convolutions, dilations 1,1,2,3), average and maximum pooling over the picture, a small head."""

    def __init__(self, ch=16, hidden=64, body=None):
        super().__init__()
        if body is None:
            L, c = [], 1
            for d in (1, 1, 2, 3):
                L += [nn.Conv2d(c, ch, 3, padding=d, dilation=d), nn.GroupNorm(4, ch), nn.ReLU()]
                c = ch
            body = nn.Sequential(*L)
        self.body = body
        self.head = nn.Sequential(nn.Linear(2 * ch, hidden), nn.ReLU(), nn.Linear(hidden, 10))

    def forward(self, x):
        f = self.body(norm_image(x))
        return self.head(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))


# ---------------------------------------------------------------- teaching the four patch tasks

def teach_patch_tasks(seed, bar=0.99, max_steps=1500, ch=16):
    """Teach the four patch tasks in order (edge, direction, disc, tone), each until all tasks taught so far
    are at least `bar` right on 2,000 unseen patches (tested every 50 steps), with mixed lessons: every step
    trains the new task and the two earlier tasks doing worst (earlier tasks tested every 10 steps on 400 patches).
    The body is a CropReader body (GroupNorm), weights open throughout.
    Returns (reader, heads, steps_used, val accuracy, train data, val data)."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    train = make_patch_data(4000, rng); val = make_patch_data(2000, np.random.default_rng(seed + 500))
    reader = CropReader(ch, norm="gn"); heads = PatchHeads(ch)
    opt = torch.optim.Adam(list(reader.body.parameters()) + list(heads.parameters()), lr=3e-3)
    small_val = {t: tuple(a[:400] for a in val[t]) for t in TASKS}
    steps_used = {}
    for k, task in enumerate(TASKS):
        old = TASKS[:k]; worst = old[:2]
        for step in range(1, max_steps + 1):
            if old and step % 10 == 1:
                acc = patch_accuracy(heads, reader.body, small_val, old)
                worst = sorted(old, key=lambda t: acc[t])[:2]
            loss = 0
            for t in [task] + worst:
                idx = rng.integers(0, 4000, 64)
                loss = loss + patch_loss(heads, reader.body, t, train[t][0][idx], train[t][1][idx])[0]
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 50 == 0:
                acc = patch_accuracy(heads, reader.body, val, TASKS[:k + 1])
                if all(acc[t] >= bar for t in TASKS[:k + 1]):
                    break
        steps_used[task] = step
    return reader, heads, steps_used, patch_accuracy(heads, reader.body, val), train, val
