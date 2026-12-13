"""Afterstate value learning by self-play (one-move negamax bootstrap), with a
conv body (shared across board sizes) and one head per game.

Value of an afterstate = result for the player who just moved, in [-1, 1].
The policy picks the legal move whose afterstate has the highest value, reading
the board once (no search). Terminal afterstates are trained on exact results.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from games import Game, Yardstick

torch.set_num_threads(1)


def encode(boards, mover, rep):
    """boards (...,n) int8, mover scalar or array broadcastable to leading dims -> float tensor (R,ch,?)."""
    b = torch.as_tensor(boards)
    m = torch.as_tensor(mover)
    while m.dim() < b.dim() - 1:
        m = m.unsqueeze(-1)
    if rep == "rel":
        mine = (b == m.unsqueeze(-1)).float()
        theirs = ((b != 0) & (b != m.unsqueeze(-1))).float()
        return torch.stack([mine, theirs], -2)  # (...,2,n)
    if rep == "abs":
        x = (b == 1).float()
        o = (b == 2).float()
        t = (m == 1).float().unsqueeze(-1).expand_as(x)
        return torch.stack([x, o, t], -2)
    raise ValueError(rep)


def in_channels(rep):
    return {"rel": 2, "abs": 3}[rep]


class Body(nn.Module):
    def __init__(self, rep, C):
        super().__init__()
        self.rep, self.C = rep, C
        self.c1 = nn.Conv2d(in_channels(rep), C, 3, padding=1)
        self.c2 = nn.Conv2d(C, C, 3, padding=1)

    def forward(self, x):  # (R,ch,rows,cols)
        return F.relu(self.c2(F.relu(self.c1(x))))


class Head(nn.Module):
    def __init__(self, n, C, H):
        super().__init__()
        self.n, self.C, self.H = n, C, H
        self.l1 = nn.Linear(C * n, H)
        self.l2 = nn.Linear(H, 1)

    def forward(self, f):
        return torch.tanh(self.l2(F.relu(self.l1(f.flatten(1)))).squeeze(-1))


class Net(nn.Module):
    """A body and a dict of heads (one per game)."""

    def __init__(self, rep="rel", C=8, body=None):
        super().__init__()
        self.rep = rep
        self.body = body if body is not None else Body(rep, C)
        self.heads = nn.ModuleDict()

    def add_head(self, game: Game, H):
        self.heads[game.name] = Head(game.n, self.body.C, H)

    def value(self, game: Game, boards, mover):
        """boards (R,n); mover int or (R,) -> (R,) values"""
        x = encode(boards, mover, self.rep)  # (R,ch,n)
        x = x.reshape(x.shape[0], x.shape[1], game.rows, game.cols)
        return self.heads[game.name](self.body(x))

    def macs(self, game: Game):
        """connection uses per question for this game's head (weights only)."""
        C, n = self.body.C, game.n
        H = self.heads[game.name].H
        return n * 9 * in_channels(self.rep) * C + n * 9 * C * C + C * n * H + H

    # ---- growth and pruning (head units and body channels) ---------------
    def grow_head(self, game: Game, k=1):
        h = self.heads[game.name]
        H = h.H
        l1 = nn.Linear(h.C * h.n, H + k)
        l2 = nn.Linear(H + k, 1)
        with torch.no_grad():
            l1.weight[:H] = h.l1.weight
            l1.bias[:H] = h.l1.bias
            nn.init.normal_(l1.weight[H:], std=0.1)
            l1.bias[H:] = 0
            l2.weight[:, :H] = h.l2.weight
            l2.weight[:, H:] = 0
            l2.bias[:] = h.l2.bias
        h.l1, h.l2, h.H = l1, l2, H + k

    def keep_head(self, game: Game, keep):
        h = self.heads[game.name]
        keep = torch.as_tensor(keep)
        l1 = nn.Linear(h.C * h.n, len(keep))
        l2 = nn.Linear(len(keep), 1)
        with torch.no_grad():
            l1.weight[:] = h.l1.weight[keep]
            l1.bias[:] = h.l1.bias[keep]
            l2.weight[:] = h.l2.weight[:, keep]
            l2.bias[:] = h.l2.bias
        h.l1, h.l2, h.H = l1, l2, len(keep)

    def head_activity(self, game, boards, mover, rows=4000):
        h = self.heads[game.name]
        idx = np.random.RandomState(0).choice(len(boards), min(rows, len(boards)), replace=False)
        with torch.no_grad():
            x = encode(boards[idx], mover[idx], self.rep)
            x = x.reshape(len(idx), x.shape[1], game.rows, game.cols)
            a = F.relu(h.l1(self.body(x).flatten(1)))
            return (a * h.l2.weight).abs().mean(0).numpy()  # contribution per unit


class Learner:
    """Self-play learner. Counts games, rows used and connection uses (work)."""

    def __init__(self, game: Game, net: Net, yard: Yardstick, lr=2e-3, eps=0.2, batch=32, seed=0,
                 freeze_body=False, shared_work=None):
        self.g, self.net, self.y = game, net, yard
        self.eps, self.B = eps, batch
        self.rng = np.random.RandomState(seed)
        self.freeze_body = freeze_body
        self.lr = lr
        self.make_opt()
        self.games = 0
        self.work = 0.0          # connection uses: every question, train or test
        self.rows_train = 0
        self.history = []

    def params(self):
        ps = list(self.net.heads[self.g.name].parameters())
        if not self.freeze_body:
            ps += list(self.net.body.parameters())
        return ps

    def make_opt(self):
        self.opt = torch.optim.Adam(self.params(), lr=self.lr)

    def _count(self, rows, train=False):
        self.work += rows * self.net.macs(self.g) * (3 if train else 1)

    def selfplay_round(self):
        g, net, B = self.g, self.net, self.B
        boards = np.zeros((B, g.n), np.int8)
        alive = np.ones(B, bool)
        prev = None  # afterstates by previous mover (B,n), previous mover
        self.games += B
        p = 1
        for ply in range(g.n):
            idx = np.nonzero(alive)[0]
            if len(idx) == 0:
                break
            A, cells = g.after_all(boards[idx], p)
            legal = cells >= 0
            win = g.wins(A, p) & legal
            full = (ply + 1 == g.n)
            R = len(idx) * g.M
            with torch.no_grad():
                V = net.value(g, A.reshape(R, g.n), p).reshape(len(idx), g.M).numpy()
            self._count(R)
            Vm = np.where(legal, V, -9)
            xs, ts = [], []
            if prev is not None:  # bootstrap for the previous mover's afterstate
                best = Vm.max(1)
                still = prev[1][idx]  # previous afterstate non-terminal flag
                xs.append(prev[0][idx][still]); ts.append(-best[still])
            # exact terminal rows
            term = legal & (win | full)
            if term.any():
                b, m = np.nonzero(term)
                xs.append(A[b, m]); ts.append(np.where(win[b, m], 1.0, 0.0))
            # choose
            noisy = Vm + self.rng.rand(*Vm.shape) * 1e-6
            greedy = noisy.argmax(1)
            rnd = np.array([self.rng.choice(np.nonzero(l)[0]) for l in legal])
            pick = np.where(self.rng.rand(len(idx)) < self.eps, rnd, greedy)
            ch = A[np.arange(len(idx)), pick]
            ended = win[np.arange(len(idx)), pick] | full
            if xs:
                X = np.concatenate(xs); T = np.concatenate(ts).astype(np.float32)
                self.train_rows(X, T, p if prev is None else None, ply, p)
            newprev = np.zeros((B, g.n), np.int8)
            newprev[idx] = ch
            nonterm = np.zeros(B, bool)
            nonterm[idx] = ~ended
            prev = (newprev, nonterm)
            boards[idx] = ch
            alive[idx[ended]] = False
            p = 3 - p

    def train_rows(self, X, T, _unused, ply, p):
        """X: afterstate boards, each paired with its own mover. Mover is inferred from piece counts."""
        ones = (X == 1).sum(1)
        twos = (X == 2).sum(1)
        mover = np.where(ones > twos, 1, 2)  # who just moved: first player has one more piece
        v = self.net.value(self.g, X, torch.as_tensor(mover))
        loss = F.mse_loss(v, torch.as_tensor(T))
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.rows_train += len(X)
        self._count(len(X), train=True)

    # ---- the exact yardstick ---------------------------------------------
    def score(self, count=True, game=None, y=None):
        g = game or self.g
        y = y or self.y
        R = y.N * g.M
        with torch.no_grad():
            V = self.net.value(g, y.after.reshape(R, g.n), np.repeat(y.player, g.M)).reshape(y.N, g.M).numpy()
        if count:
            self.work += R * self.net.macs(g)
        V = np.where(y.legal, V, -9)
        pick = V.argmax(1)
        ok = y.good[np.arange(y.N), pick]
        return float(ok.mean())


def run_until(L: Learner, target=1.0, max_games=200000, eval_every=20, log=None, stop_extra=None):
    """Train until the exact score reaches `target`. Returns dict of measurements."""
    first = None
    while L.games < max_games:
        for _ in range(eval_every):
            L.selfplay_round()
        for gr in L.opt.param_groups:
            gr['lr'] = L.lr * max(0.05, 1 - L.games / max_games)
        s = L.score()
        L.history.append((L.games, s, L.work))
        if log:
            log(L.games, s)
        if s >= target:
            return dict(games=L.games, score=s, work=L.work, reached=True)
    return dict(games=L.games, score=L.history[-1][1], work=L.work, reached=False)
