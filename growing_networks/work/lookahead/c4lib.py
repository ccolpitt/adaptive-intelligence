"""Exact Connect Four helpers for the `lookahead` agent (round thirteen, 20261216).

solve(pos, mask, plies) -> score for the side to move, from the C solver (c4solve.c):
  +(100 - p) the mover wins with the stone placed at total ply p; -(100 - p) the opponent wins
  with its stone at ply p; 0 a draw. distance_plies = 100 - |score| - plies (plies of the position).
Moves are columns 0..6. A position is (pos, mask, plies) in the bit layout of harness BitBoard.
"""
import ctypes, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(HERE, "libc4solve.so"))
_lib.c4_solve.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_longlong]
_lib.c4_solve.restype = ctypes.c_int
_lib.c4_nodes.restype = ctypes.c_longlong
_lib.c4_clear.restype = None

H1, HEIGHT, WIDTH = 7, 6, 7
BOTTOM = sum(1 << (c * H1) for c in range(WIDTH))
BOARD = BOTTOM * ((1 << HEIGHT) - 1)


def clear():
    _lib.c4_clear()


def solve(pos, mask, plies, limit=0):
    return _lib.c4_solve(pos, mask, plies, limit)


def nodes():
    return _lib.c4_nodes()


def legal(mask):
    return [c for c in range(WIDTH) if not (mask >> (HEIGHT - 1 + c * H1)) & 1]


def play(pos, mask, col):
    """Successor (pos, mask) seen from the next mover; the mover's stone is added to mask."""
    return pos ^ mask, mask | (mask + (1 << (col * H1)))


def is_win(pos, mask, col):
    p = pos | ((mask + (1 << (col * H1))) & (((1 << HEIGHT) - 1) << (col * H1)))
    m = p & (p >> 1)
    if m & (m >> 2): return True
    m = p & (p >> H1)
    if m & (m >> (2 * H1)): return True
    m = p & (p >> HEIGHT)
    if m & (m >> (2 * HEIGHT)): return True
    m = p & (p >> (HEIGHT + 2))
    if m & (m >> (2 * (HEIGHT + 2))): return True
    return False


def move_scores(pos, mask, plies, limit=0):
    """Exact score (mover's view) of every legal move; None where the node limit was hit."""
    out = {}
    for c in legal(mask):
        if is_win(pos, mask, c):
            out[c] = 100 - (plies + 1)
            continue
        np_, nm = play(pos, mask, c)
        s = solve(np_, nm, plies + 1, limit)
        out[c] = None if s == 1000 else -s
    return out


def to_obs(pos, mask):
    """Network input: (2, 6, 7) float, channel 0 mover's stones, channel 1 the other's, row 0 = top."""
    obs = np.zeros((2, HEIGHT, WIDTH), dtype=np.float32)
    opp = pos ^ mask
    for c in range(WIDTH):
        for r in range(HEIGHT):  # r = 0 bottom
            bit = 1 << (c * H1 + r)
            if pos & bit: obs[0, HEIGHT - 1 - r, c] = 1
            if opp & bit: obs[1, HEIGHT - 1 - r, c] = 1
    return obs


_lib.c4_solve_depth.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
_lib.c4_solve_depth.restype = ctypes.c_int


def move_scores_depth(pos, mask, plies, depth, limit=0):
    """Teacher scores of every legal move from a search of `depth` plies counted from the position
    (a move uses the first ply). Forced results inside the horizon are exact (+-(100-p));
    beyond it a bounded guess in -49..49."""
    out = {}
    for c in legal(mask):
        if is_win(pos, mask, c):
            out[c] = 100 - (plies + 1)
            continue
        np_, nm = play(pos, mask, c)
        s = _lib.c4_solve_depth(np_, nm, plies + 1, depth - 1, limit)
        out[c] = None if s == 1000 else -s
    return out
