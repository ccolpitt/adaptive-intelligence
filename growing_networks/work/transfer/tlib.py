"""Round ten, `transfer`: a board-size-independent value network, a self-play learner
(from the bridge agent's, with a random-winner option and layer freezing), exact scoring
on a fixed sample of positions, and a resumable run function.

Network (weights do not depend on board size): three 3x3 convolution layers (c1, c2, c3,
C channels, ReLU), then the mean and the maximum of c3's output over all cells (2C numbers),
then one hidden layer (h1) and one output (h2). The output is the value of the position
just after a move, for the player who moved, in [-1, 1].
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from games import Game, Yardstick  # noqa: E402
import tnet  # noqa: E402

torch.set_num_threads(1)

ROOT = Path("/local/home/cmcol/projects/adaptive-intelligence")
RUNS = ROOT / "swarm" / "agents" / "transfer" / "runs"

# name -> (rows, cols, k in a row, pieces fall)
DEFS = {
    "ttt": (3, 3, 3, False),
    "d43k3": (3, 4, 3, True),
    "d44k3": (4, 4, 3, True),
    "d45k3": (4, 5, 3, True),
    "d44k4": (4, 4, 4, True),
    "d45k4": (4, 5, 4, True),
}
_G, _Y = {}, {}
SAMPLE = 20000          # positions in the scoring sample (all positions if fewer)


def game(name):
    if name not in _G:
        r, c, k, g = DEFS[name]
        _G[name] = Game(name, r, c, k, g)
    return _G[name]


def yard(name):
    """Yardstick over all reachable positions, cut to a fixed random sample of SAMPLE positions."""
    if name not in _Y:
        y = Yardstick(game(name))
        if y.N > SAMPLE:
            idx = np.sort(np.random.RandomState(7).choice(y.N, SAMPLE, replace=False))
            for a in ("boards", "player", "good", "legal", "vals", "best", "after"):
                setattr(y, a, getattr(y, a)[idx])
            y.N = SAMPLE
        _Y[name] = y
    return _Y[name]


class Net(nn.Module):
    def __init__(self, C=16, H=32):
        super().__init__()
        self.c1 = nn.Conv2d(2, C, 3, padding=1)
        self.c2 = nn.Conv2d(C, C, 3, padding=1)
        self.c3 = nn.Conv2d(C, C, 3, padding=1)
        self.h1 = nn.Linear(2 * C, H)
        self.h2 = nn.Linear(H, 1)

    GROUPS = {"c1": ("c1",), "c2": ("c2",), "c3": ("c3",), "head": ("h1", "h2")}

    def forward(self, x):
        x = F.relu(self.c3(F.relu(self.c2(F.relu(self.c1(x))))))
        f = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)
        return torch.tanh(self.h2(F.relu(self.h1(f))).squeeze(-1))

    def value(self, g, boards, mover):
        x = tnet.encode(boards, mover, "rel")
        x = x.reshape(x.shape[0], 2, g.rows, g.cols)
        return self(x)

    def params_of(self, groups):
        ps = []
        for gname in groups:
            for m in self.GROUPS[gname]:
                ps += list(getattr(self, m).parameters())
        return ps


def carry_from(src: Net, dst: Net, groups):
    for gname in groups:
        for m in Net.GROUPS[gname]:
            getattr(dst, m).load_state_dict(getattr(src, m).state_dict())


class Learner(tnet.Learner):
    def __init__(self, g, net, y, lr=2e-3, eps=0.7, batch=32, seed=0, frozen=(), random_winner=False):
        self.frozen = tuple(frozen)
        self.random_winner = random_winner
        super().__init__(g, net, y, lr=lr, eps=eps, batch=batch, seed=seed)

    def params(self):
        return self.net.params_of([k for k in Net.GROUPS if k not in self.frozen])

    def _count(self, rows, train=False):
        self.work += rows * (3 if train else 1)       # rows the network was asked about (forward counts 1, training 3)

    def train_rows(self, X, T, _u, ply, p):
        if self.random_winner:
            ones, twos = (X == 1).sum(1), (X == 2).sum(1)
            mover = np.where(ones > twos, 1, 2)
            term = self.g.wins(X, mover[:, None, None]) | ((X != 0).all(1))
            T = T.copy()
            T[term] = self.rng.choice([-1.0, 1.0], size=int(term.sum())).astype(np.float32)
        super().train_rows(X, T, _u, ply, p)

    def score(self, count=True, game=None, y=None):
        g, y = game or self.g, y or self.y
        R = y.N * g.M
        with torch.no_grad():
            V = self.net.value(g, y.after.reshape(R, g.n), np.repeat(y.player, g.M)).reshape(y.N, g.M).numpy()
        if count:
            self.work += R
        V = np.where(y.legal, V, -9)
        return float(y.good[np.arange(y.N), V.argmax(1)].mean())


def score_net(net, name):
    """Exact score of a network on a game, not counted anywhere."""
    L = Learner(game(name), net, yard(name))
    return L.score(count=False)


THRESH = (0.80, 0.90, 0.95, 0.97, 0.98)


def play(L, max_games, eval_every=10, thresholds=THRESH, stop_at=None, probe=None, hook=None):
    """Train L for max_games (one round = 32 games; scored every eval_every rounds = 320 games).
    probe: optional Learner on another game, scored uncounted at each evaluation.
    hook(): called after each evaluation (used for practice on the earlier game)."""
    cross, curve = {}, []
    g0 = L.games
    t0 = time.time()
    while L.games - g0 < max_games:
        for _ in range(eval_every):
            L.selfplay_round()
        for gr in L.opt.param_groups:
            gr["lr"] = L.lr * max(0.05, 1 - (L.games - g0) / max_games)
        s = L.score(count=False)
        row = dict(games=L.games - g0, score=s)
        if probe is not None:
            row["probe"] = probe.score(count=False)
        curve.append(row)
        for t in thresholds:
            if s >= t and str(t) not in cross:
                cross[str(t)] = L.games - g0
        if stop_at is not None and s >= stop_at:
            break
        if hook:
            hook()
    return dict(cross=cross, final=curve[-1]["score"], best=max(c["score"] for c in curve),
                games=L.games - g0, curve=curve, seconds=round(time.time() - t0, 1))


def run_dir(exp):
    d = RUNS / exp
    d.mkdir(parents=True, exist_ok=True)
    return d


def pretrain(chain, seed, random_winner=False, cap=20000, stop_at=0.95):
    """Train a network on each game of `chain` in turn, each until it scores `stop_at` (or `cap` games).
    random_winner: single-game chain, trained with random winners for exactly as many games as the real
    pretraining of the same game used for this seed. Returns (state_dict, [record per stage]); cached."""
    chain = tuple(chain)
    tag = "pre-" + "+".join(chain) + ("-rand" if random_winner else "") + f"-s{seed}"
    d = run_dir("pre")
    jf, wf = d / f"{tag}.json", d / f"{tag}.pt"
    if jf.exists() and wf.exists():
        return torch.load(wf), json.loads(jf.read_text())
    net = Net()
    recs = []
    if random_winner:
        assert len(chain) == 1
        _, real = pretrain(chain, seed)
        n = real[-1]["games_used"]
        torch.manual_seed(1000 + seed)
        L = Learner(game(chain[0]), net, yard(chain[0]), seed=1000 + seed, random_winner=True)
        r = play(L, n)
        r["games_used"] = L.games
        recs.append(r)
    else:
        if len(chain) > 1:
            sd, recs = pretrain(chain[:-1], seed, cap=cap, stop_at=stop_at)
            net.load_state_dict(sd)
            recs = list(recs)
        torch.manual_seed(1000 + seed + 17 * len(chain))
        L = Learner(game(chain[-1]), net, yard(chain[-1]), seed=1000 + seed + 17 * len(chain))
        r = play(L, cap, stop_at=stop_at)
        r["games_used"] = L.games
        r["game"] = chain[-1]
        recs.append(r)
    torch.save(net.state_dict(), wf)
    jf.write_text(json.dumps(recs))
    return net.state_dict(), recs


def second(exp, name, second_game, seed, chain=None, random_winner=False,
           carry=("c1", "c2", "c3", "head"), frozen=(), games=20000, practice=0, measure_first=True):
    """One run on the second game (resumable: a finished run is read back).
    chain=None: from nothing. Else a tuple of earlier games, each learned to 0.95 first.
    practice: rounds (32 games each) of the most recent earlier game played after every evaluation.
    Record: curve (games on the second game, exact score, and exact score on the earlier game),
    games needed to reach each set score, games spent on the earlier games."""
    jf = run_dir(exp) / f"{name}-s{seed}.json"
    if jf.exists():
        return json.loads(jf.read_text())
    torch.manual_seed(seed)
    net = Net()
    pre = None
    if chain:
        sd, pre = pretrain(chain, seed, random_winner)
        src = Net()
        src.load_state_dict(sd)
        carry_from(src, net, carry)
    L = Learner(game(second_game), net, yard(second_game), seed=seed, frozen=frozen)
    probe = hook = P = None
    first_before = None
    if chain and measure_first:
        fg = chain[-1]
        probe = Learner(game(fg), net, yard(fg), seed=0)
        first_before = probe.score(count=False)
        if practice:
            P = Learner(game(fg), net, yard(fg), seed=seed + 500, lr=1e-3)
            hook = lambda: [P.selfplay_round() for _ in range(practice)]
    r = play(L, games, probe=probe, hook=hook)
    r.update(name=name, seed=seed, chain=list(chain) if chain else None, second=second_game,
             random_winner=random_winner, carry=list(carry) if chain else None, frozen=list(frozen),
             earlier_games=[p["games_used"] for p in pre] if pre else [],
             earlier_final=[p["final"] for p in pre] if pre else [],
             earlier_games_total=sum(p["games_used"] for p in pre) if pre else 0,
             practice_games=(P.games if P else 0), first_before=first_before,
             first_after=(probe.score(count=False) if probe else None))
    jf.write_text(json.dumps(r))
    return r
