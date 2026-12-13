"""exp-065: three games on one network, all weights shared: tic-tac-toe (3 by 3, a piece goes in any empty
cell, learned from the exact solver's answers), then the falling-piece 4 by 4 three-in-a-row game (self-play),
then Connect Four (self-play). While a later game trains, the earlier games are tested exactly every cycle
and repaired (mixed lessons) when their score slips. One seed per process; not resumable (short run).
    python experiments/games_three.py --seed 1 --out DIR [--c4-games 800]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "growing_networks" / "work" / "bridge"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import games_run as gr  # noqa: E402
from games import Game, Yardstick  # noqa: E402

SPEC = {"ttt": dict(game=Game("ttt", 3, 3, 3, False), cells=True, n=3),
        "small": dict(game=Game("d44k3", 4, 4, 3, True), cells=False, n=4)}
_Y = {}


def yard(name):
    if name not in _Y:
        y = Yardstick(SPEC[name]["game"])
        p = y.player
        me = (y.boards == p[:, None]).astype(np.float32)
        them = ((y.boards != 0) & (y.boards != p[:, None])).astype(np.float32)
        n = SPEC[name]["n"]
        _Y[name] = dict(y=y, X=torch.from_numpy(np.stack([me, them], 1).reshape(-1, 2, n, n)),
                        tgt=torch.from_numpy(y.good.astype(np.float32) / y.good.sum(1, keepdims=True)),
                        best=torch.from_numpy(y.best.astype(np.float32)), legal=torch.from_numpy(y.legal))
    return _Y[name]


def exact(net, name):
    """(share of all reachable positions where the no-search move keeps the perfect-play result, wrong positions)"""
    d = yard(name)
    y = d["y"]
    net.eval()
    with torch.inference_mode():
        lg, _ = net(d["X"], cells=SPEC[name]["cells"])
    lg = lg.numpy().copy()
    lg[~y.legal] = -1e9
    ok = y.good[np.arange(y.N), lg.argmax(1)]
    return float(ok.mean()), np.nonzero(~ok)[0]


def teach(trainer, name, steps, rng, with_c4=True, mix_all=False):
    """joint steps: positions of game `name` that are currently wrong (exact answers as targets), plus a
    normal batch from the trainer's replay buffer when it has one"""
    d = yard(name)
    net = trainer.net
    _, wrong = exact(net, name)
    if len(wrong) == 0:
        return 0
    net.train()
    for _ in range(steps):
        idx = rng.choice(wrong, size=64, replace=len(wrong) < 64)
        if mix_all:   # half the batch from every position, so what is right stays right
            idx[32:] = rng.integers(0, d['y'].N, 32)
        idx = torch.from_numpy(idx)
        lg, v = net(d["X"][idx], cells=SPEC[name]["cells"])
        lg = lg.masked_fill(~d["legal"][idx], -1e9)
        loss = -(d["tgt"][idx] * F.log_softmax(lg, 1)).sum(1).mean() + F.mse_loss(v, d["best"][idx])
        if with_c4 and len(trainer.buffer) >= trainer.cfg.batch_size:
            b = random.sample(trainer.buffer, trainer.cfg.batch_size)
            lc, vc = net(torch.from_numpy(np.stack([x[0] for x in b])).float())
            tp = torch.from_numpy(np.stack([x[1] for x in b])).float()
            tv = torch.tensor([x[2] for x in b], dtype=torch.float32)
            loss = loss - (tp * F.log_softmax(lc, 1)).sum(1).mean() + F.mse_loss(vc, tv)
        trainer.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        trainer.optimizer.step()
    trainer._look_cache.clear()
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--c4-games", type=int, default=800)
    ap.add_argument("--small-max", type=int, default=1500)
    ap.add_argument("--small-until", type=float, default=0.90)
    ap.add_argument("--trigger", type=float, default=0.93)
    ap.add_argument("--target", type=float, default=0.95)
    a = ap.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / f"three_s{a.seed}.jsonl"
    rng = np.random.default_rng(a.seed)
    tr = {g: gr.make_trainer(g, a.seed, "fcn", 50) for g in ("c4", "small")}
    for g in tr:
        gr.GAMES_BY_TRAINER[id(tr[g])] = gr.GAMES[g]
    tr["small"].net = tr["c4"].net
    net = tr["c4"].net
    opt = torch.optim.Adam(net.parameters(), lr=gr.HP["lr"], weight_decay=gr.HP["weight_decay"])
    tr["small"].optimizer = opt
    tr["c4"].optimizer = opt
    t0 = time.time()

    def rec(stage, **kw):
        row = {"stage": stage, "seconds": round(time.time() - t0), **kw}
        with open(log, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    rec("start", ttt=exact(net, "ttt")[0], small=exact(net, "small")[0])
    # stage 1: tic-tac-toe from the exact solver's answers (no self-play), blocks of 50 steps
    tsteps = 0
    while exact(net, "ttt")[0] < 0.99 and tsteps < 2000:
        tsteps += teach(tr["small"], "ttt", 50, rng, with_c4=False, mix_all=True)
    rec("ttt_done", ttt=exact(net, "ttt")[0], steps=tsteps, small=exact(net, "small")[0])
    # stage 2: the small game by self-play, tic-tac-toe repaired when it slips
    games = 0
    repair = 0
    while games < a.small_max:
        gr.play_cycle(tr["small"], 100, 2)
        games += 100
        for _ in range(6):
            if exact(net, "ttt")[0] >= a.target:
                break
            repair += teach(tr["small"], "ttt", 30, rng)
        s = exact(net, "small")[0]
        rec("small", games=games, small=s, ttt=exact(net, "ttt")[0], repair_steps=repair)
        if s >= a.small_until:
            break
    # stage 3: Connect Four by self-play; both earlier games repaired when they slip
    c4g = 0
    while c4g < a.c4_games:
        gr.play_cycle(tr["c4"], 200, 2)
        c4g += 200
        before = {g: exact(net, g)[0] for g in ("ttt", "small")}
        for g in ("ttt", "small"):
            for k in range(7):
                if exact(net, g)[0] >= (a.trigger if k == 0 else a.target):
                    break
                repair += teach(tr["c4"], g, 30, rng)
        rec("c4", c4_games=c4g, ttt=exact(net, "ttt")[0], small=exact(net, "small")[0], before=before,
            repair_steps=repair, ladder=gr.with_fine(tr["c4"], gr.ladder_score(tr["c4"], 2)))
    torch.save(net.state_dict(), a.out / f"three_s{a.seed}.final.pt")
    rec("done")


if __name__ == "__main__":
    main()
