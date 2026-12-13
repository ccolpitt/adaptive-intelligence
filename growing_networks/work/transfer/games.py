"""Small connect-k games on a rows x cols board, with or without falling pieces,
plus an exact solver and an exact yardstick (share of ALL reachable positions
where the policy's move keeps the value perfect play allows).

Cells are numbered row*cols+col, row 0 at the top. Players are 1 (first) and 2.
"""
from __future__ import annotations
import sys
import numpy as np

sys.setrecursionlimit(10000)


class Game:
    def __init__(self, name, rows, cols, k, gravity):
        self.name, self.rows, self.cols, self.k, self.gravity = name, rows, cols, k, gravity
        self.n = rows * cols
        self.M = cols if gravity else self.n  # number of move slots
        L = []
        for r in range(rows):
            for c in range(cols):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    er, ec = r + dr * (k - 1), c + dc * (k - 1)
                    if 0 <= er < rows and 0 <= ec < cols:
                        L.append([(r + dr * i) * cols + c + dc * i for i in range(k)])
        self.lines = np.array(L, dtype=np.int64)

    def move_cells(self, boards):
        """boards (B,n) -> cells (B,M) each move slot would fill, -1 if illegal."""
        B = boards.shape[0]
        if not self.gravity:
            return np.where(boards == 0, np.arange(self.n)[None, :], -1)
        g = boards.reshape(B, self.rows, self.cols)
        h = (g != 0).sum(1)
        row = self.rows - 1 - h
        cell = row * self.cols + np.arange(self.cols)[None, :]
        return np.where(h < self.rows, cell, -1)

    def wins(self, boards, p):
        return (boards[..., self.lines] == p).all(-1).any(-1)

    def after_all(self, boards, p):
        """afterstates of player p moving in every slot: (B,M,n), cells (B,M)."""
        cells = self.move_cells(boards)
        B = boards.shape[0]
        A = np.repeat(boards[:, None, :], self.M, 1).copy()
        b, m = np.nonzero(cells >= 0)
        A[b, m, cells[b, m]] = p
        return A, cells

    def solve(self):
        """dict state(bytes) -> (player, {slot: value}) for every reachable non-terminal state."""
        memo = {}
        rows, cols, n, grav, M = self.rows, self.cols, self.n, self.gravity, self.M
        lines = [tuple(l) for l in self.lines.tolist()]
        cell_lines = [[l for l in lines if c in l] for c in range(n)]

        def won(b, c, p):
            return any(all(b[i] == p for i in l) for l in cell_lines[c])

        def val(b):
            if b in memo:
                return memo[b][2]
            ones = b.count(1)
            twos = b.count(2)
            p = 1 if ones == twos else 2
            arr = bytearray(b)
            mv = {}
            for s in range(M):
                if grav:
                    c = None
                    for r in range(rows - 1, -1, -1):
                        if arr[r * cols + s] == 0:
                            c = r * cols + s
                            break
                    if c is None:
                        continue
                else:
                    if arr[s] != 0:
                        continue
                    c = s
                arr[c] = p
                if won(arr, c, p):
                    v = 1
                elif ones + twos + 1 == n:
                    v = 0
                else:
                    v = -val(bytes(arr))
                arr[c] = 0
                mv[s] = v
            best = max(mv.values())
            memo[b] = (p, mv, best)
            return best

        val(bytes(n))
        return {k: (v[0], v[1]) for k, v in memo.items()}


GAMES = {
    "ttt": Game("ttt", 3, 3, 3, False),
    "c4": Game("c4", 6, 7, 4, True),
}


class Yardstick:
    """All reachable positions of a small game, with the moves that keep perfect-play value."""

    def __init__(self, game: Game):
        self.g = game
        sol = game.solve()
        keys = sorted(sol.keys())
        self.N = len(keys)
        self.boards = np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(self.N, game.n).astype(np.int8)
        self.player = np.array([sol[k][0] for k in keys], dtype=np.int8)
        M = game.M
        self.good = np.zeros((self.N, M), bool)
        self.legal = np.zeros((self.N, M), bool)
        self.vals = np.full((self.N, M), -9, np.int8)
        for i, k in enumerate(keys):
            mv = sol[k][1]
            best = max(mv.values())
            for s, v in mv.items():
                self.legal[i, s] = True
                self.vals[i, s] = v
                if v == best:
                    self.good[i, s] = True
        self.best = np.array([max(sol[k][1].values()) for k in keys], np.int8)
        A = np.zeros((self.N, M, game.n), np.int8)
        for p in (1, 2):
            idx = np.nonzero(self.player == p)[0]
            A[idx], _ = game.after_all(self.boards[idx], p)
        self.after = A


if __name__ == "__main__":
    import time
    cands = [("ttt", Game("ttt", 3, 3, 3, False)), ("d44k3", Game("d44k3", 4, 4, 3, True)),
             ("d43k3", Game("d43k3", 3, 4, 3, True)), ("d44k4", Game("d44k4", 4, 4, 4, True)),
             ("d45k3", Game("d45k3", 4, 5, 3, True)), ("d45k4", Game("d45k4", 4, 5, 4, True))]
    for name, g in cands:
        t = time.time()
        s = g.solve()
        first = s[bytes(g.n)]
        print(name, "states", len(s), "first-player value", max(first[1].values()),
              "sec", round(time.time() - t, 1), flush=True)
