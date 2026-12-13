"""Positions, the picture-reading front end, and the pair (front end + champion).

Everything runs on one thread. Use through `taskset -c 8` with
OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.tasks.connect4 import Connect4Env  # noqa: E402
from perception.render import (View, render, sample_view, obs_to_labels,  # noqa: E402
                               labels_to_obs, ROWS, COLS)

torch.set_num_threads(1)
CHAMPION = "connect4-L5-pol-00190"


def load_champion():
    module = torch.jit.load(str(ROOT / "store" / "archive" / f"{CHAMPION}.pt"), map_location="cpu",
                            _extra_files={"metadata.json": ""})
    module.eval()
    return module


def champion_q(module):
    def q(obs):
        with torch.no_grad():
            logits, _ = module(torch.from_numpy(np.ascontiguousarray(obs)).float().unsqueeze(0))
            return logits.squeeze(0).numpy()
    return q


# ---------------------------------------------------------------- positions

def make_positions(n: int, seed: int, champion=None, exclude: set | None = None):
    """n distinct positions (mover-perspective obs), from games of mixed play:
    each game is random play for a random number of moves; half the games use
    the champion (sampled, temperature 1 over its move scores) for both sides.
    Returns obs array (n,2,6,7) float32."""
    rng = np.random.default_rng(seed)
    seen = set(exclude) if exclude else set()
    out = []
    while len(out) < n:
        env = Connect4Env()
        env.reset()
        use_champ = champion is not None and rng.random() < 0.5
        stop = int(rng.integers(0, 40))
        for t in range(stop + 1):
            if env.done:
                break
            key = env.board.tobytes() + bytes([env.current_player % 3])
            obs = env.obs()
            k = obs_to_labels(obs).tobytes()
            if k not in seen and len(out) < n:
                seen.add(k)
                out.append(obs)
            legal = env.legal_actions()
            if use_champ:
                with torch.no_grad():
                    lg, _ = champion(torch.from_numpy(obs).unsqueeze(0))
                lg = lg.squeeze(0).numpy()[legal]
                p = np.exp(lg - lg.max()); p /= p.sum()
                a = int(rng.choice(legal, p=p))
            else:
                a = int(rng.choice(legal))
            env.step(a)
    return np.stack(out)


def position_keys(obs):
    return {obs_to_labels(o).tobytes() for o in obs}


def render_batch(obs, rng, view_kwargs=None, views=None):
    """Pictures (n,1,H,W). All views in a batch must have equal picture size,
    so views are drawn per picture from `view_kwargs` (cells fixed within a call)."""
    view_kwargs = view_kwargs or {}
    pics = []
    for i, o in enumerate(obs):
        v = views[i] if views is not None else sample_view(rng, **view_kwargs)
        pics.append(render(o, v, rng))
    return np.stack(pics)[:, None]


# ---------------------------------------------------------------- front end

class FrontEndV1(nn.Module):
    """picture (1,H,W) -> logits (3,6,7): per cell empty / mine / theirs.
    Three 3x3 convolutions, an adaptive average pool to the 6 by 7 board grid
    (so any cell size works), then two 1x1 convolutions."""

    def __init__(self, ch=32, pool_in=None):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU())
        self.head = nn.Sequential(nn.Conv2d(ch, 2 * ch, 1), nn.ReLU(), nn.Conv2d(2 * ch, 3, 1))

    def forward(self, x):
        h = self.body(x)
        h = F.adaptive_avg_pool2d(h, (ROWS, COLS))
        return self.head(h)


class FrontEnd(nn.Module):
    """Version 2. Per-pixel features from four 3x3 convolutions (dilations 1,1,2,3,
    receptive field 17 pixels), a per-pixel 1x1 readout of 3 classes, then the
    class evidence is averaged over the board area (the picture without its blank
    margin) in a 6 by 7 grid. The margin is a known property of the picture format."""

    def __init__(self, ch=16, margin=4):
        super().__init__()
        self.margin = margin
        layers, c_in = [], 1
        for d in (1, 1, 2, 3):
            layers += [nn.Conv2d(c_in, ch, 3, padding=d, dilation=d), nn.BatchNorm2d(ch), nn.ReLU()]
            c_in = ch
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Conv2d(ch, 2 * ch, 1), nn.ReLU(), nn.Conv2d(2 * ch, 3, 1))

    def forward(self, x):
        h = self.head(self.body(x))
        m = self.margin
        h = h[:, :, m:h.shape[2] - m, m:h.shape[3] - m]
        return F.adaptive_avg_pool2d(h, (ROWS, COLS))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def train_frontend(pics, labels, seed, epochs=30, lr=2e-3, bs=64, net=None, verbose=False,
                   time_limit=None):
    """pics (n,1,H,W) float32, labels (n,6,7) int64. Returns trained net."""
    import time
    torch.manual_seed(seed)
    net = net or FrontEnd()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(pics)
    X = torch.from_numpy(pics); Y = torch.from_numpy(labels)
    steps_total = epochs * max(1, (n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps_total)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    net.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                sched.step(); continue
            loss = F.cross_entropy(net(X[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if verbose:
            print(f"  epoch {ep} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
        if time_limit and time.time() - t0 > time_limit:
            break
    net.eval()
    return net


def read_pictures(net, pics, bs=512):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(pics), bs):
            out.append(net(torch.from_numpy(pics[i:i + bs])).argmax(1).numpy())
    return np.concatenate(out)


def reading_scores(net, pics, labels):
    pred = read_pictures(net, pics)
    cell = float((pred == labels).mean())
    board = float((pred == labels).all(axis=(1, 2)).mean())
    return cell, board


# ------------------------------------------------------------ the pair

class Pair:
    """A q-function for the yardstick: draw the position as a picture with a
    view drawn from `view_fn(rng)`, read it with the front end, give what was
    read to the champion. Counts boards read and boards misread."""

    def __init__(self, net, champ_q, view_fn, seed=0):
        self.net, self.champ_q, self.view_fn = net, champ_q, view_fn
        self.rng = np.random.default_rng(seed)
        self.reads = 0; self.wrong_boards = 0; self.cells = 0; self.wrong_cells = 0

    def __call__(self, obs):
        pic = render(obs, self.view_fn(self.rng), self.rng)
        with torch.no_grad():
            pred = self.net(torch.from_numpy(pic)[None, None]).argmax(1)[0].numpy()
        true = obs_to_labels(obs)
        bad = int((pred != true).sum())
        self.reads += 1; self.cells += true.size; self.wrong_cells += bad
        self.wrong_boards += bad > 0
        return self.champ_q(labels_to_obs(pred))


def train_multi(groups, seed, steps, lr=2e-3, bs=64, net=None, loss_fn=None):
    """Train on several picture sizes: `groups` is a list of (pics, labels); every
    step draws a batch from one group (chosen at random), since pictures of
    different sizes cannot share a batch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = net or FrontEnd()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    gx = [torch.from_numpy(p) for p, _ in groups]
    gy = [torch.from_numpy(y) for _, y in groups]
    net.train()
    for _ in range(steps):
        k = int(rng.integers(len(groups)))
        idx = torch.from_numpy(rng.choice(len(gx[k]), size=min(bs, len(gx[k])), replace=False))
        loss = F.cross_entropy(net(gx[k][idx]), gy[k][idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net


class PictureBody(nn.Module):
    """picture -> the 64 x 6 x 7 numbers the champion's own convolution body would produce.
    Per-pixel dilated convolutions, an average pool over the board area to 6 x 7, then two 3x3
    convolutions with 64 channels and a ReLU at the end (as the champion's body ends)."""

    def __init__(self, ch=32, margin=4):
        super().__init__()
        self.margin = margin
        layers, c_in = [], 1
        for d in (1, 1, 2, 3):
            layers += [nn.Conv2d(c_in, ch, 3, padding=d, dilation=d), nn.BatchNorm2d(ch), nn.ReLU()]
            c_in = ch
        self.pix = nn.Sequential(*layers)
        self.cells = nn.Sequential(nn.Conv2d(ch, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                                   nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())

    def forward(self, x):
        h = self.pix(x)
        m = self.margin
        h = h[:, :, m:h.shape[2] - m, m:h.shape[3] - m]
        return self.cells(F.adaptive_avg_pool2d(h, (ROWS, COLS)))


class PicturePolicy(nn.Module):
    """A new picture body feeding the champion's own two heads, which stay frozen."""

    def __init__(self, champion, body=None):
        super().__init__()
        self.body = body or PictureBody()
        self.pf, self.po = champion.policy_fc, champion.policy_out
        self.vf, self.vo = champion.value_fc, champion.value_out
        for m in (self.pf, self.po, self.vf, self.vo):
            for p in m.parameters():
                p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        # the frozen heads hold no batch statistics; nothing else to hold in eval
        return self

    def forward(self, x):
        h = self.body(x).flatten(1)
        return self.po(torch.relu(self.pf(h))), torch.tanh(self.vo(torch.relu(self.vf(h)))).squeeze(-1)

    def trainable_params(self):
        return sum(p.numel() for p in self.body.parameters())
