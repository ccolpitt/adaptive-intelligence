"""Round five: a Connect Four board drawn anywhere inside a larger picture, a locator that
finds it (top-left corner of the cell grid and size of a cell, in pixels, sub-pixel), a crop step
that cuts the board out at a fixed size, and a reader of the crop.

Picture ("canvas"): H x W grey levels (default 76 x 88), background grey 0.8, board = frame rectangle
(0.35) from -0.3 to 6.3 cells down and -0.3 to 7.3 cells across, holding the 42 cells (disc on hole).
Cell size and corner are real numbers, so half-pixel offsets and fractional sizes are drawn exactly.

Parameters per picture: s (pixels per cell), oy, ox (pixel position of the top-left corner of cell
(0,0)), brightness, contrast, noise.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from perception.render import ROWS, COLS, FRAME, HOLE, MINE, THEIRS, obs_to_labels

H, W = 76, 88
BG = 0.8
CROP_S = 6          # pixels per cell in the crop
CROP_M = 2          # blank-ish border in the crop (pixels)
CROP_H, CROP_W = ROWS * CROP_S + 2 * CROP_M, COLS * CROP_S + 2 * CROP_M


def render_canvas(obs, s, oy, ox, brightness, contrast, noise, rng, bg=BG, h=H, w=W):
    """obs (n,2,6,7); s, oy, ox, brightness, contrast, noise: arrays (n,). Returns (n,h,w) float32."""
    n = len(obs)
    s = np.asarray(s, np.float32); oy = np.asarray(oy, np.float32); ox = np.asarray(ox, np.float32)
    lab = np.stack([obs_to_labels(o) for o in obs])                       # (n,6,7) 0 empty 1 mine 2 theirs
    vals = np.array([HOLE, MINE, THEIRS], np.float32)[lab]
    py = (np.arange(h, dtype=np.float32) + 0.5)[None, :, None]
    px = (np.arange(w, dtype=np.float32) + 0.5)[None, None, :]
    u = (py - oy[:, None, None]) / s[:, None, None]                       # (n,h,1) in cells
    v = (px - ox[:, None, None]) / s[:, None, None]                       # (n,1,w)
    inside = (u > -0.3) & (u < ROWS + 0.3) & (v > -0.3) & (v < COLS + 0.3)
    r = np.clip(np.floor(u), 0, ROWS - 1).astype(np.int64)
    c = np.clip(np.floor(v), 0, COLS - 1).astype(np.int64)
    fu = u - r - 0.5; fv = v - c - 0.5
    dist = np.sqrt(fu ** 2 + fv ** 2) * s[:, None, None]
    disc = np.clip(0.4 * s[:, None, None] - dist + 0.5, 0.0, 1.0)
    on_cell = (u >= 0) & (u < ROWS) & (v >= 0) & (v < COLS)
    val = vals[np.arange(n)[:, None, None], r, c]
    cell = FRAME + np.where(on_cell, disc, 0.0) * (val - FRAME)
    pic = np.where(inside, cell, bg).astype(np.float32)
    ct = np.asarray(contrast, np.float32)[:, None, None]; br = np.asarray(brightness, np.float32)[:, None, None]
    pic = 0.5 + ct * (pic - 0.5) + br
    nz = np.asarray(noise, np.float32)[:, None, None]
    pic = pic + nz * rng.standard_normal(pic.shape).astype(np.float32)
    return np.clip(pic, 0.0, 1.0).astype(np.float32)


def sample_params(n, rng, s=(6.0, 8.0), margin_pos=None, noise=(0.0, 0.1), bright=(0.0, 0.0),
                  contrast=(1.0, 1.0), centre_window=None, h=H, w=W):
    """Random picture parameters. The board is placed so that it lies fully inside the canvas.
    centre_window=(dy,dx): board centre drawn within +-dy, +-dx pixels of the canvas centre
    (None: anywhere the board fits)."""
    ss = rng.uniform(*s, size=n).astype(np.float32)
    bh = (ROWS + 0.6) * ss; bw = (COLS + 0.6) * ss                       # board extent in pixels
    oy = np.zeros(n, np.float32); ox = np.zeros(n, np.float32)
    for i in range(n):
        for _ in range(100):
            if centre_window is None:
                top = rng.uniform(0, h - bh[i]); left = rng.uniform(0, w - bw[i])
            else:
                cy = h / 2 + rng.uniform(-centre_window[0], centre_window[0])
                cx = w / 2 + rng.uniform(-centre_window[1], centre_window[1])
                top = cy - bh[i] / 2; left = cx - bw[i] / 2
            if top >= 0 and left >= 0 and top + bh[i] <= h and left + bw[i] <= w:
                break
        oy[i] = top + 0.3 * ss[i]; ox[i] = left + 0.3 * ss[i]
    return dict(s=ss, oy=oy, ox=ox,
                brightness=rng.uniform(*bright, size=n).astype(np.float32),
                contrast=rng.uniform(*contrast, size=n).astype(np.float32),
                noise=rng.uniform(*noise, size=n).astype(np.float32))


def make_pictures(obs, rng, **kw):
    p = sample_params(len(obs), rng, **kw)
    return render_canvas(obs, p["s"], p["oy"], p["ox"], p["brightness"], p["contrast"], p["noise"], rng), p


def norm_image(x):
    """per-picture standardisation (x: (n,1,h,w)): removes brightness, divides out contrast."""
    m = x.mean((1, 2, 3), keepdim=True)
    sd = x.std((1, 2, 3), keepdim=True) + 1e-3
    return (x - m) / sd


# ------------------------------------------------------------------ locator

class Locator(nn.Module):
    """canvas (n,1,H,W) -> (oy, ox, s). Strided + dilated convolutions give a map one cell per 4 pixels;
    a spatial soft-max over the map picks the board's centre (so a board at a place never seen in
    training still has its centre found, since all convolutions are shift-equivariant); a second
    per-place channel, averaged under the same weights, gives the cell size."""

    def __init__(self, ch=32, s_base=6.0, s_amp=2.0):
        super().__init__()
        self.s_base, self.s_amp = s_base, s_amp
        L = [nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
             nn.Conv2d(16, ch, 3, stride=2, padding=1), nn.BatchNorm2d(ch), nn.ReLU()]
        for d in (1, 2, 4, 4):
            L += [nn.Conv2d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm2d(ch), nn.ReLU()]
        self.body = nn.Sequential(*L)
        self.out = nn.Conv2d(ch, 4, 1)      # heat, size, dy, dx (offset of centre from the map place, in pixels)

    def forward(self, x):
        x = norm_image(x)
        f = self.out(self.body(x))
        n, _, gh, gw = f.shape
        heat = F.softmax(f[:, 0].reshape(n, -1), 1).reshape(n, gh, gw)
        ys = (torch.arange(gh, dtype=torch.float32) * 4 + 2.0)[None, :, None]
        xs = (torch.arange(gw, dtype=torch.float32) * 4 + 2.0)[None, None, :]
        cy = (heat * (ys + 4 * f[:, 2])).sum((1, 2)); cx = (heat * (xs + 4 * f[:, 3])).sum((1, 2))
        s = self.s_base + self.s_amp * (heat * f[:, 1]).sum((1, 2))
        oy = cy - (ROWS / 2) * s; ox = cx - (COLS / 2) * s
        return torch.stack([oy, ox, s], 1)


def locator_loss(pred, p):
    t = torch.stack([torch.from_numpy(p["oy"]), torch.from_numpy(p["ox"]), torch.from_numpy(p["s"])], 1)
    w = torch.tensor([1.0, 1.0, 6.0])         # size error counts about 6 pixels per cell fractions
    return (F.smooth_l1_loss(pred, t, reduction="none", beta=0.5) * w).mean()


def crop_board(x, oy, ox, s, margin=CROP_M):
    """Cut the board out at CROP_S pixels per cell with `margin` pixels around the cell grid.
    x (n,1,H,W); oy, ox, s tensors (n,)."""
    n, _, h, w = x.shape
    out_h, out_w = ROWS * CROP_S + 2 * margin, COLS * CROP_S + 2 * margin
    CROP_M_ = margin
    i = torch.arange(out_h, dtype=torch.float32) + 0.5
    j = torch.arange(out_w, dtype=torch.float32) + 0.5
    u = (i - CROP_M_) / CROP_S; v = (j - CROP_M_) / CROP_S                  # cells
    ysrc = oy[:, None] + u[None, :] * s[:, None]                          # (n,out_h)
    xsrc = ox[:, None] + v[None, :] * s[:, None]
    gy = (2 * ysrc / h - 1)[:, :, None].expand(n, out_h, out_w)
    gx = (2 * xsrc / w - 1)[:, None, :].expand(n, out_h, out_w)
    grid = torch.stack([gx, gy], -1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


class CropReader(nn.Module):
    """crop (n,1,CROP_H,CROP_W) -> logits (n,3,6,7). Same body as the round-four reader (four 3x3
    convolutions, dilations 1,1,2,3, a 1x1 per-pixel readout, evidence averaged over the board area),
    with the picture standardised first."""

    def __init__(self, ch=16, norm="bn"):
        super().__init__()
        L, c_in = [], 1
        for d in (1, 1, 2, 3):
            nm = nn.BatchNorm2d(ch) if norm == "bn" else nn.GroupNorm(4, ch)   # gn: no running statistics
            L += [nn.Conv2d(c_in, ch, 3, padding=d, dilation=d), nm, nn.ReLU()]
            c_in = ch
        self.body = nn.Sequential(*L)
        self.head = nn.Sequential(nn.Conv2d(ch, 2 * ch, 1), nn.ReLU(), nn.Conv2d(2 * ch, 3, 1))

    def forward(self, crop):
        h = self.head(self.body(norm_image(crop)))
        m = CROP_M
        h = h[:, :, m:h.shape[2] - m, m:h.shape[3] - m]
        return F.adaptive_avg_pool2d(h, (ROWS, COLS))


def jitter_params(p_idx, rng, sd_pos=0.8, sd_scale=0.03):
    """true corner and size with error like the locator's, for training the reader."""
    n = len(p_idx["s"])
    s = p_idx["s"] * (1 + sd_scale * rng.standard_normal(n)).astype(np.float32)
    oy = p_idx["oy"] + sd_pos * rng.standard_normal(n).astype(np.float32)
    ox = p_idx["ox"] + sd_pos * rng.standard_normal(n).astype(np.float32)
    # keep the board centre where the true one is: shift by the change in size
    oy = oy + (p_idx["s"] - s) * ROWS / 2; ox = ox + (p_idx["s"] - s) * COLS / 2
    return torch.from_numpy(oy), torch.from_numpy(ox), torch.from_numpy(s)


class BoardFinderReader(nn.Module):
    """locator -> crop -> reader."""

    def __init__(self, locator=None, reader=None):
        super().__init__()
        self.locator = locator or Locator()
        self.reader = reader or CropReader()

    def forward(self, x):
        p = self.locator(x)
        return self.reader(crop_board(x, p[:, 0], p[:, 1], p[:, 2]))


def train_locator(pics, p, seed, steps, lr=3e-3, bs=64, net=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = net or Locator()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    X = torch.from_numpy(pics)[:, None]
    net.train()
    for _ in range(steps):
        idx = rng.choice(len(X), size=min(bs, len(X)), replace=False)
        pb = {k: v[idx] for k, v in p.items()}
        loss = locator_loss(net(X[idx]), pb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net


def train_reader(pics, p, labels, seed, steps, lr=2e-3, bs=64, net=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed + 1)
    net = net or CropReader()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    X = torch.from_numpy(pics)[:, None]; Y = torch.from_numpy(labels)
    net.train()
    for _ in range(steps):
        idx = rng.choice(len(X), size=min(bs, len(X)), replace=False)
        pb = {k: v[idx] for k, v in p.items()}
        oy, ox, s = jitter_params(pb, rng)
        loss = F.cross_entropy(net(crop_board(X[idx], oy, ox, s)), Y[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net


def read_canvas(model, pics, bs=256):
    out, par = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(pics), bs):
            x = torch.from_numpy(pics[i:i + bs])[:, None]
            p = model.estimate(x) if hasattr(model, "estimate") else model.locator(x)
            par.append(p.numpy())
            out.append(model.reader(crop_board(x, p[:, 0], p[:, 1], p[:, 2])).argmax(1).numpy())
    return np.concatenate(out), np.concatenate(par)


# ------------------------------------------------------------------ refinement (second look)
REF_M = 12


def refine_targets(p, oy_e, ox_e, s_e):
    """true corner and size in the coordinates of a crop cut with the estimate (oy_e, ox_e, s_e)"""
    t_oy = (torch.from_numpy(p["oy"]) - oy_e) / s_e * CROP_S + REF_M
    t_ox = (torch.from_numpy(p["ox"]) - ox_e) / s_e * CROP_S + REF_M
    t_s = torch.from_numpy(p["s"]) / s_e * CROP_S
    return torch.stack([t_oy, t_ox, t_s], 1)


def apply_refinement(refiner, x, est):
    """est (n,3) = (oy, ox, s). Cut a wide crop at the estimate, let the refiner say where the board is in
    it, and map back to canvas coordinates."""
    oy, ox, s = est[:, 0], est[:, 1], est[:, 2]
    c = crop_board(x, oy, ox, s, margin=REF_M)
    q = refiner(c)
    return torch.stack([oy + (q[:, 0] - REF_M) / CROP_S * s, ox + (q[:, 1] - REF_M) / CROP_S * s, s * q[:, 2] / CROP_S], 1)


def train_refiner(pics, p, seed, steps, lr=3e-3, bs=64, sd_pos=1.5, sd_scale=0.08):
    torch.manual_seed(seed); rng = np.random.default_rng(seed + 2)
    net = Locator(s_base=6.0, s_amp=1.0)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    X = torch.from_numpy(pics)[:, None]
    net.train()
    for _ in range(steps):
        idx = rng.choice(len(X), size=min(bs, len(X)), replace=False)
        pb = {k: v[idx] for k, v in p.items()}
        oy, ox, s = jitter_params(pb, rng, sd_pos, sd_scale)
        c = crop_board(X[idx], oy, ox, s, margin=REF_M)
        t = refine_targets(pb, oy, ox, s)
        loss = (F.smooth_l1_loss(net(c), t, reduction="none", beta=0.5) * torch.tensor([1.0, 1.0, 6.0])).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net


class RefinedFinderReader(nn.Module):
    """locator -> refiner (repeated `rounds` times) -> crop -> reader."""

    def __init__(self, locator, refiner, reader, rounds=2):
        super().__init__()
        self.locator, self.refiner, self.reader, self.rounds = locator, refiner, reader, rounds

    def estimate(self, x):
        est = self.locator(x)
        for _ in range(self.rounds):
            est = apply_refinement(self.refiner, x, est)
        return est

    def forward(self, x):
        p = self.estimate(x)
        return self.reader(crop_board(x, p[:, 0], p[:, 1], p[:, 2]))
