"""Round six: the lower seeing rungs on the counting pictures (24 x 24, three colour planes)."""
from __future__ import annotations

import numpy as np

from perception.counting import S, HUES, make_picture


def make_edge_picture(rng, kind, noise_max=0.1, contrast=(0.2, 0.7)):
    """kind 0: no edge (flat grey); 1 vertical, 2 horizontal, 3 and 4 the two diagonals. Soft by one pixel,
    boundary within 6 pixels of the centre, a hue, noise."""
    b = rng.uniform(0.25, 0.75)
    c = rng.uniform(*contrast)
    pol = 1 if rng.random() < 0.5 else -1
    if not 0.02 <= b + pol * c <= 0.98:
        pol = -pol
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) + 0.5 - S / 2
    off = rng.uniform(-6, 6)
    if kind == 0:
        m = np.zeros((S, S), np.float32)
    else:
        d = [xx - off, yy - off, (xx - yy) / 1.4142 - off, (xx + yy) / 1.4142 - off][kind - 1]
        m = np.clip(d + 0.5, 0, 1)
    h = int(rng.integers(4))
    pic = np.full((3, S, S), b, np.float32) + pol * c * m[None] * HUES[h][:, None, None]
    pic = pic + rng.normal(0, rng.uniform(0, noise_max), pic.shape)
    return np.clip(pic, 0, 1).astype(np.float32)


RUNGS = ["light or dark", "high or low contrast", "edge direction", "shape", "colour", "shape and colour"]
RUNG_OUT = {"light or dark": 2, "high or low contrast": 2, "edge direction": 5, "shape": 3, "colour": 4,
            "shape and colour": 12}


def make_rung_set(rung, n, rng):
    X = np.zeros((n, 3, S, S), np.float32)
    y = np.zeros(n, np.int64)
    ALL = ("line", "dot", "square")
    i = 0
    while i < n:
        k = int(rng.integers(1, 5))
        if rung == "edge direction":
            kind = int(rng.integers(5))
            X[i] = make_edge_picture(rng, kind)
            y[i] = kind
            i += 1
            continue
        if rung == "high or low contrast":
            hi = rng.random() < 0.5
            p, l = make_picture(rng, k, ALL, contrast=(0.45, 0.7) if hi else (0.15, 0.3), noise_max=0.1,
                                orient_same=False)
            lab = int(hi)
        elif rung == "light or dark":
            p, l = make_picture(rng, k, ALL, contrast=(0.12, 0.7), noise_max=0.1, orient_same=False)
            lab = l["polarity"] if p is not None else 0
        elif rung == "shape":
            p, l = make_picture(rng, k, ALL, noise_max=0.1, shape_same=True, orient_same=False)
            lab = l["shape"] if p is not None else 0
        elif rung == "colour":
            p, l = make_picture(rng, k, ALL, noise_max=0.1, orient_same=False)
            lab = l["hue"] if p is not None else 0
        else:
            p, l = make_picture(rng, k, ALL, noise_max=0.1, shape_same=True, orient_same=False)
            lab = l["shape"] * 4 + l["hue"] if p is not None else 0
        if p is None:
            continue
        X[i] = p
        y[i] = lab
        i += 1
    return X, y
