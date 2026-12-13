"""Draw a Connect Four position as a grey-scale picture.

The input is the symbolic board the policy already uses: two 6x7 grids,
plane 0 = the mover's pieces, plane 1 = the opponent's. The picture is one
grey-scale channel with values in [0, 1].

Settings (a `View`):
  cell        side of one board cell in pixels (the disc is about 0.8 of it)
  dx, dy      shift of the whole board inside the picture, in pixels
  brightness  added to every pixel (0 = unchanged)
  contrast    multiplies the distance from mid-grey (1 = unchanged)
  noise       standard deviation of Gaussian noise added to each pixel
  margin      blank border around the board, in pixels, before the shift

Grey levels before brightness/contrast: frame 0.35, empty hole 0.05,
the mover's disc 0.95, the opponent's disc 0.65.
Picture size depends on `cell` and `margin` only (not on the shift): the
shift moves the board inside a picture of fixed size, and anything pushed
off the edge is cut.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

ROWS, COLS = 6, 7
FRAME, HOLE, MINE, THEIRS = 0.35, 0.05, 0.95, 0.65


@dataclass(frozen=True)
class View:
    cell: int = 6
    dx: int = 0
    dy: int = 0
    brightness: float = 0.0
    contrast: float = 1.0
    noise: float = 0.0
    margin: int = 4

    def size(self):
        return (ROWS * self.cell + 2 * self.margin, COLS * self.cell + 2 * self.margin)


_disc_cache = {}


def _disc(cell: int) -> np.ndarray:
    """Soft-edged disc mask of side `cell`, about 0.8 of the cell across."""
    if cell not in _disc_cache:
        c = (cell - 1) / 2.0
        yy, xx = np.mgrid[0:cell, 0:cell]
        r = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
        _disc_cache[cell] = np.clip(0.4 * cell - r + 0.5, 0.0, 1.0).astype(np.float32)
    return _disc_cache[cell]


def clean_picture(obs: np.ndarray, view: View) -> np.ndarray:
    """The picture without brightness, contrast or noise (but with the shift)."""
    h, w = view.size()
    big = np.full((h, w), FRAME, dtype=np.float32)
    s = view.cell
    disc = _disc(s)
    for r in range(ROWS):
        for c in range(COLS):
            y0 = view.margin + r * s
            x0 = view.margin + c * s
            val = MINE if obs[0, r, c] > 0.5 else THEIRS if obs[1, r, c] > 0.5 else HOLE
            big[y0:y0 + s, x0:x0 + s] = FRAME + disc * (val - FRAME)
    if view.dx or view.dy:
        out = np.full((h, w), FRAME, dtype=np.float32)
        dy, dx = view.dy, view.dx
        ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
        xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
        out[yd, xd] = big[ys, xs]
        big = out
    return big


def render(obs: np.ndarray, view: View, rng: np.random.Generator | None = None) -> np.ndarray:
    pic = clean_picture(obs, view)
    pic = 0.5 + view.contrast * (pic - 0.5) + view.brightness
    if view.noise > 0:
        rng = rng or np.random.default_rng()
        pic = pic + rng.normal(0.0, view.noise, pic.shape).astype(np.float32)
    return np.clip(pic, 0.0, 1.0).astype(np.float32)


def sample_view(rng, cells=(6,), shift=2, noise=(0.0, 0.1), brightness=(0.0, 0.0),
                contrast=(1.0, 1.0), margin=4) -> View:
    """Draw a random view: cell from a list, shifts in [-shift, shift], the rest uniform."""
    return View(cell=int(rng.choice(cells)), dx=int(rng.integers(-shift, shift + 1)),
                dy=int(rng.integers(-shift, shift + 1)),
                brightness=float(rng.uniform(*brightness)), contrast=float(rng.uniform(*contrast)),
                noise=float(rng.uniform(*noise)), margin=margin)


def labels_to_obs(labels: np.ndarray) -> np.ndarray:
    """labels (6,7) in {0 empty, 1 mine, 2 theirs} -> obs (2,6,7)."""
    out = np.zeros((2, ROWS, COLS), dtype=np.float32)
    out[0] = labels == 1
    out[1] = labels == 2
    return out


def obs_to_labels(obs: np.ndarray) -> np.ndarray:
    return (obs[0] > 0.5).astype(np.int64) + (obs[1] > 0.5).astype(np.int64) * 2
