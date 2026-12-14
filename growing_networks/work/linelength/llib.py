"""Round eleven, `linelength`: can what a network learned about three in a row carry over to four in a row?

Builds on the `transfer` agent's code (growing_networks/work/transfer/tlib.py): same games, same exact
scoring, same self-play learner. New here: networks that are told the winning length k as an input
(`kin`), networks that apply the same pattern detectors again to their own output (`rec`), and networks
with a layer that counts how many in a row a learned detector has seen along each of the four line
directions (`run`, and `runk`, which also compares that count with k inside the layer).

Every network is an ordinary torch.nn.Module. The game's length k reaches it only as an input plane.
Nothing outside the network switches anything on or off while it is being taught or asked.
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

TR = Path(__file__).resolve().parent.parent / "transfer"
sys.path.insert(0, str(TR))
import tlib  # noqa: E402
import tnet  # noqa: E402

torch.set_num_threads(1)
ROOT = Path("/local/home/cmcol/projects/adaptive-intelligence")
RUNS = ROOT / "swarm" / "agents" / "linelength" / "runs"

# games added to the transfer agent's table: name -> (rows, cols, k, pieces fall)
for _n, _d in {"d44k2": (4, 4, 2, True), "d44k3": (4, 4, 3, True), "d44k4": (4, 4, 4, True),
               "d45k2": (4, 5, 2, True), "d45k3": (4, 5, 3, True), "d54k3": (5, 4, 3, True),
               "d54k2": (5, 4, 2, True)}.items():
    tlib.DEFS[_n] = _d
game, yard = tlib.game, tlib.yard

DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))      # along a row, down a column, the two diagonals


def _prev(r, dr, dc):
    """value of r at the previous cell along direction (dr, dc); 0 outside the board."""
    R, C = r.shape[-2:]
    p = F.pad(r, (1, 1, 1, 1))
    return p[..., 1 - dr:1 - dr + R, 1 - dc:1 - dc + C]


class LNet(nn.Module):
    """kind: plain (no length input) | kin (length input) | rec | run | runk.
    All take the board as two planes (my pieces, their pieces) and, except `plain`, a third constant plane k/4."""

    def __init__(self, kind="plain", C=16, H=32, D=4):
        super().__init__()
        self.kind, self.C, self.D = kind, C, D
        cin = 2 if kind == "plain" else 3
        self.c1 = nn.Conv2d(cin, C, 3, padding=1)
        if kind in ("plain", "kin", "run", "runk"):
            self.c2 = nn.Conv2d(C, C, 3, padding=1)
        if kind in ("plain", "kin"):
            self.c3 = nn.Conv2d(C, C, 3, padding=1)
            nf = 2 * C
        elif kind == "rec":
            self.cr = nn.Conv2d(C, C, 3, padding=1)     # one detector layer, applied three times in turn
            nf = 2 * C
        else:
            self.gate = nn.Conv2d(C, 4 * D, 1)           # D "is this cell part of my line" detectors per direction
            nf = 2 * C + 1 + (4 * D if kind == "run" else 3 * 4 * D)
        self.h1 = nn.Linear(nf, H)
        self.h2 = nn.Linear(H, 1)

    def forward(self, x, k):
        if self.kind == "plain":
            x = x[:, :2]
        x = F.relu(self.c1(x))
        if self.kind in ("plain", "kin"):
            x = F.relu(self.c3(F.relu(self.c2(x))))
        elif self.kind == "rec":
            for _ in range(3):
                x = F.relu(self.cr(x))
        else:
            x = F.relu(self.c2(x))
        f = [x.mean((2, 3)), x.amax((2, 3))]
        if self.kind in ("run", "runk"):
            B, _, R, Cc = x.shape
            a = torch.sigmoid(self.gate(x)).reshape(B, 4, self.D, R, Cc)
            rs = []
            for d, (dr, dc) in enumerate(DIRS):
                ad, r = a[:, d], torch.zeros_like(a[:, d])
                for _ in range(4):
                    r = ad * (1 + _prev(r, dr, dc))     # run length of the detector, ending at each cell
                rs.append(r.amax((2, 3)))               # longest run seen anywhere on the board, (B, D)
            rm = torch.cat(rs, 1)                       # (B, 4D)
            kk = k.reshape(-1, 1)
            if self.kind == "run":
                f += [rm]
            else:                                       # runs at least k, k-1, k-2 long, as numbers from 0 to 1
                f += [torch.clamp(rm - (kk - 1 - j), 0, 1) for j in range(3)]
            f.append(kk / 4)
        return torch.tanh(self.h2(F.relu(self.h1(torch.cat(f, 1)))).squeeze(-1))

    def value(self, g, boards, mover):
        x = tnet.encode(boards, mover, "rel")
        x = x.reshape(x.shape[0], 2, g.rows, g.cols)
        k = torch.full((x.shape[0],), float(g.k))
        x = torch.cat([x, (k / 4).reshape(-1, 1, 1, 1).expand(-1, 1, g.rows, g.cols)], 1)
        return self(x, k)


class Learner(tlib.Learner):
    clip = None     # largest size of the combined gradient of one update (None: no limit)

    def params(self):
        return list(self.net.parameters())

    def train_rows(self, X, T, _u, ply, p):
        if self.clip is None:
            return super().train_rows(X, T, _u, ply, p)
        ones, twos = (X == 1).sum(1), (X == 2).sum(1)
        mover = np.where(ones > twos, 1, 2)
        if self.random_winner:
            term = self.g.wins(X, mover[:, None, None]) | ((X != 0).all(1))
            T = T.copy()
            T[term] = self.rng.choice([-1.0, 1.0], size=int(term.sum())).astype(np.float32)
        v = self.net.value(self.g, X, torch.as_tensor(mover))
        loss = F.mse_loss(v, torch.as_tensor(T))
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params(), self.clip)
        self.opt.step()
        self.rows_train += len(X)
        self._count(len(X), train=True)


def sd_copy(sd):
    return {k: v.clone() for k, v in sd.items()}


def score_net(net, name):
    return Learner(game(name), net, yard(name)).score(count=False)


def run_dir(exp):
    d = RUNS / exp
    d.mkdir(parents=True, exist_ok=True)
    return d


def pretrain(kind, stages, seed, rw=False, cap=9000):
    """Teach `kind` network in turn each stage of `stages`; a stage is a tuple of games taught together
    (one round of 32 games on each in turn) until the exact score on every game of the stage is at least
    0.95 (0.90 when the stage has a four-in-a-row game, which is slow), or `cap` games per game.
    rw: the winner of every finished game is decided by a coin flip (the control), for as many games per
    stage as the real teaching used. Returns (state_dict, records); cached on disk."""
    stages = tuple(tuple(s) for s in stages)
    tag = f"pre-{kind}-" + "_".join("+".join(s) for s in stages) + ("-rw" if rw else "") + f"-s{seed}"
    d = run_dir("pre")
    jf, wf = d / f"{tag}.json", d / f"{tag}.pt"
    if jf.exists() and wf.exists():
        return torch.load(wf), json.loads(jf.read_text())
    net = LNet(kind)
    torch.manual_seed(seed)
    recs = []
    if rw:
        _, real = pretrain(kind, stages, seed, cap=cap)
        net = LNet(kind)
        for st, rr in zip(stages, real):
            Ls = [Learner(game(g), net, yard(g), seed=2000 + seed + i, random_winner=True) for i, g in enumerate(st)]
            for L in Ls[1:]:
                L.opt = Ls[0].opt
            n = rr["games_used"]
            r = _mixed(_steady(Ls), n, None)
            r["games_used"] = n
            recs.append(r)
    else:
        for si, st in enumerate(stages):
            Ls = [Learner(game(g), net, yard(g), seed=1000 + seed + 17 * si + i) for i, g in enumerate(st)]
            for L in Ls[1:]:
                L.opt = Ls[0].opt
            stop = 0.90 if any(game(g).k >= 4 for g in st) else 0.95
            r = _mixed(_steady(Ls), cap, stop)
            r["games_used"] = Ls[0].games
            r["stage"] = list(st)
            recs.append(r)
    torch.save(net.state_dict(), wf)
    jf.write_text(json.dumps(recs))
    return net.state_dict(), recs


def _steady(Ls):
    """Games taught in alternation need a gentler step: learning rate 1e-3 (not 2e-3) and the combined gradient of an
    update limited to 0.3. Without this the network of a mixed stage often collapsed to one move for every position
    (found in a short test: 3 of 3 starts collapsed at 2e-3, 0 of 3 at 1e-3 with the limit)."""
    if len(Ls) > 1:
        for L in Ls:
            L.lr, L.clip = 1e-3, 0.3
        for gr in Ls[0].opt.param_groups:
            gr["lr"] = 1e-3
    return Ls


def _mixed(Ls, max_games, stop):
    """Teach the learners (one network) in turn, 10 rounds each, then score each; stop when all reach `stop`."""
    t0 = time.time()
    curve = []
    while Ls[0].games < max_games:
        for L in Ls:
            for _ in range(10):
                L.selfplay_round()
        frac = 1 - Ls[0].games / max_games
        for L in Ls:
            for gr in L.opt.param_groups:
                gr["lr"] = L.lr * max(0.05, frac)
        sc = [L.score(count=False) for L in Ls]
        curve.append(dict(games=Ls[0].games, scores=sc))
        if stop is not None and min(sc) >= stop:
            break
    return dict(final=curve[-1]["scores"], curve=curve, seconds=round(time.time() - t0, 1))


def second(exp, name, kind, target, seed, stages=None, rw=False, games=9000, cross_th=(0.8, 0.9, 0.95)):
    """One run on the target game. stages=None: from nothing. Else the network taught on `stages` first
    (cached), then trained `games` games on `target` with a fresh optimiser. Records the exact score on the
    target before any play on it (`zero`), the curve, and the games needed to reach each score."""
    jf = run_dir(exp) / f"{name}-s{seed}.json"
    if jf.exists():
        return json.loads(jf.read_text())
    net = LNet(kind)
    pre = []
    if stages:
        sd, pre = pretrain(kind, stages, seed, rw)
        net.load_state_dict(sd)
    else:
        torch.manual_seed(seed)
        net = LNet(kind)
    zero = score_net(net, target)
    L = Learner(game(target), net, yard(target), seed=seed)
    r = tlib.play(L, games, thresholds=cross_th)
    r.update(name=name, seed=seed, kind=kind, target=target, stages=[list(s) for s in stages] if stages else None,
             rw=rw, zero=zero, earlier_games=[p["games_used"] for p in pre],
             earlier_games_total=sum(p["games_used"] * len(p.get("stage", [0])) if p.get("stage") else p["games_used"]
                                     for p in pre))
    jf.write_text(json.dumps(r))
    return r


def zero_shot(exp, name, kind, stages, target, seed, rw=False):
    """Exact score on `target`, never played, of a network taught on `stages` (a control or a held-out length)."""
    jf = run_dir(exp) / f"{name}-s{seed}.json"
    if jf.exists():
        return json.loads(jf.read_text())
    sd, pre = pretrain(kind, stages, seed, rw)
    net = LNet(kind)
    net.load_state_dict(sd)
    r = dict(name=name, seed=seed, kind=kind, target=target, zero=score_net(net, target),
             taught_final=[p["final"] for p in pre], earlier_games=[p["games_used"] for p in pre])
    jf.write_text(json.dumps(r))
    return r
