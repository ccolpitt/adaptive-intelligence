"""Carry-over runs for the games agent (round four): the search-trained recipe
(exp-035's settings) on one network body that serves any board size.

One run = one process, resumable (state saved after every cycle, a restart
continues from it). Games:

    small  4 by 4 board, three in a row, pieces fall (23,930 reachable positions,
           scored exactly against perfect play)
    c4     6 by 7 board, four in a row (scored on the frozen solver ladder, no search)

Modes (--plan), a comma list of  game:games  steps trained in order, e.g.
    small:8000,c4:3000          pre-train on the small game, then Connect Four
    c4:3000                     from nothing
    mix:c4=200+small=50:3000    interleave: each round one cycle of 200 Connect
                                Four games then one of 50 small-game games, for
                                3000 Connect Four games in all

--init gives a file of weights (state_dict only: a fresh optimiser and an empty
replay buffer, so arms differ only in starting weights).

    python experiments/games_run.py --name NAME --seed 1 --plan c4:3000 --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "growing_networks" / "work" / "bridge"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from harness.agents.policy_value import PolicyValueConfig, PolicyValueTrainer  # noqa: E402

GAMES = {"small": dict(rows=4, cols=4, connect_n=3), "c4": dict(rows=6, cols=7, connect_n=4)}
HP = dict(lr=0.001, weight_decay=0.0001, gamma=0.99, batch_size=128,
          train_steps_per_game=4, buffer_capacity=100000, channels=64, hidden=128,
          conv_layers=3, c_puct=1.4, dirichlet_noise=0.25, sampling_moves=12,
          value_loss_weight=1.0, mirror_augmentation=True, fast_inference=True)


def make_trainer(game: str, seed: int, head_kind: str, budget: int) -> PolicyValueTrainer:
    g = GAMES[game]
    cfg = PolicyValueConfig(seed=seed, head_kind=head_kind, search_budget=budget,
                            connect_n=g["connect_n"], **HP)
    return PolicyValueTrainer(g["rows"], g["cols"], g["cols"], cfg)


_YARD = {}


def exact_score(net, game: str = "small") -> dict:
    """Share of ALL reachable positions of the small game where the move chosen
    with no search (highest move preference among legal columns) keeps the
    perfect-play result. Also the share on 'decisive' positions (some legal move
    does not keep it)."""
    from games import Game, Yardstick
    if game not in _YARD:
        _YARD[game] = Yardstick(Game("d44k3", 4, 4, 3, True))
    y = _YARD[game]
    p = y.player
    me = (y.boards == p[:, None]).astype(np.float32)
    them = ((y.boards != 0) & (y.boards != p[:, None])).astype(np.float32)
    x = torch.from_numpy(np.stack([me, them], 1).reshape(-1, 2, 4, 4))
    was = net.training
    net.eval()
    with torch.inference_mode():
        logits, _ = net(x)
    net.train(was)
    lg = logits.numpy().copy()
    lg[~y.legal] = -1e9
    pick = lg.argmax(1)
    ok = y.good[np.arange(y.N), pick]
    decisive = (y.legal & ~y.good).any(1)
    return {"exact": float(ok.mean()), "exact_decisive": float(ok[decisive].mean()),
            "positions": int(y.N), "decisive": int(decisive.sum())}


def ladder_score(trainer, workers: int) -> dict:
    from harness.tasks.connect4_ladder import SolverLadderBenchmark
    if workers > 1:
        from harness.parallel import get_pool, _score_rung, net_spec
        bench = SolverLadderBenchmark()
        spec = net_spec(trainer)
        pool = get_pool(workers)
        jobs = [(spec, d, 0, 0, False) for d in sorted(bench.rungs, reverse=True)]
        per = dict(pool.map(_score_rung, jobs))
        return {"ladder": float(np.mean(list(per.values()))),
                "per_rung": {str(k): round(v, 3) for k, v in sorted(per.items())}}
    r = SolverLadderBenchmark().score(trainer.q_function())
    return {"ladder": float(r.score), "per_rung": r.detail["per_rung"]}


def with_fine(trainer, d: dict) -> dict:
    """add the round-five finer yardstick (400 games each vs the depth-1 and depth-2 solvers)"""
    from harness.tasks.connect4_fine_yardstick import fine_score
    d["fine"] = fine_score(trainer.q_function())
    return d


def repair_steps(trainer, n_steps: int, rng) -> dict:
    """Mixed lessons for games. Each step is ONE optimiser step on a joint loss: a normal
    Connect Four batch from the replay buffer, plus a batch of the small-game positions the
    network currently gets wrong, with the exact solver's answer as target (move target:
    equal weight on every move that keeps the perfect-play result; value target: the
    perfect-play result for the player to move)."""
    import random
    import torch.nn.functional as F
    from games import Game, Yardstick
    if "small" not in _YARD:
        _YARD["small"] = Yardstick(Game("d44k3", 4, 4, 3, True))
    y = _YARD["small"]
    net = trainer.net
    p = y.player
    me = (y.boards == p[:, None]).astype(np.float32)
    them = ((y.boards != 0) & (y.boards != p[:, None])).astype(np.float32)
    X = torch.from_numpy(np.stack([me, them], 1).reshape(-1, 2, 4, 4))
    good = torch.from_numpy(y.good.astype(np.float32))
    tgt = good / good.sum(1, keepdim=True)
    best = torch.from_numpy(y.best.astype(np.float32))
    legal = torch.from_numpy(y.legal)
    net.eval()
    with torch.inference_mode():
        lg, _ = net(X)
    lg = lg.numpy().copy()
    lg[~y.legal] = -1e9
    wrong = np.nonzero(~y.good[np.arange(y.N), lg.argmax(1)])[0]
    if len(wrong) == 0:
        return {"wrong": 0}
    net.train()
    for _ in range(n_steps):
        idx = torch.from_numpy(rng.choice(wrong, size=64, replace=len(wrong) < 64))
        lgs, vs = net(X[idx])
        lgs = lgs.masked_fill(~legal[idx], -1e9)
        loss = -(tgt[idx] * F.log_softmax(lgs, 1)).sum(1).mean() + F.mse_loss(vs, best[idx])
        if len(trainer.buffer) >= trainer.cfg.batch_size:
            batch = random.sample(trainer.buffer, trainer.cfg.batch_size)
            obs = torch.from_numpy(np.stack([b[0] for b in batch])).float()
            tp = torch.from_numpy(np.stack([b[1] for b in batch])).float()
            tv = torch.tensor([b[2] for b in batch], dtype=torch.float32)
            lc, vc = net(obs)
            loss = loss - (tp * F.log_softmax(lc, 1)).sum(1).mean() + F.mse_loss(vc, tv)
        trainer.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        trainer.optimizer.step()
    trainer._look_cache.clear()
    return {"wrong": int(len(wrong))}


def play_cycle(trainer, n_games: int, workers: int) -> None:
    trainer._look_cache.clear()
    if workers > 1:
        from harness.parallel import play_games_in_processes
        for i in range(0, n_games, workers * 4):
            play_games_in_processes(trainer, min(workers * 4, n_games - i), workers)
    else:
        from harness.tasks.connect4 import Connect4Env
        g = GAMES_BY_TRAINER[id(trainer)]
        for _ in range(n_games):
            trainer.play_game(Connect4Env(rows=g["rows"], cols=g["cols"],
                                          connect_n=g["connect_n"]))


GAMES_BY_TRAINER = {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", type=Path)
    ap.add_argument("--head", default="fcn")
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--cycle", type=int, default=200, help="games per cycle")
    ap.add_argument("--small-cycle", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--score-every", type=int, default=1, help="score every k cycles")
    ap.add_argument("--extend", action="store_true", help="reopen a finished c4-only run to a larger target")
    ap.add_argument("--no-cap", action="store_true", help="ignore the CAP file")
    ap.add_argument("--stop-when", default="", help="small:exact>=0.95 : end that plan step early")
    a = ap.parse_args()
    torch.set_num_threads(1)
    run = a.out / a.name
    run.mkdir(parents=True, exist_ok=True)
    log = run / "log.jsonl"
    state_path = run / "state.ckpt"

    # parse plan into steps
    steps = []
    for item in a.plan.split(","):
        game, n = item.rsplit(":", 1)
        steps.append((game, int(n)))

    mix = None
    if steps[0][0].startswith("mix_"):
        _, n_c4, n_small = steps[0][0].split("_")
        mix = (int(n_c4), int(n_small))
    ml = None   # mixed lessons: ml_<c4 games per cycle>_<trigger %>_<target %>_<steps per block>_<max blocks>
    if steps[0][0].startswith("ml_"):
        _, n_c4, trig, targ, nst, nchk = steps[0][0].split("_")
        ml = dict(n_c4=int(n_c4), trig=int(trig) / 100, targ=int(targ) / 100, nst=int(nst), nchk=int(nchk))
    rng = np.random.default_rng(a.seed)
    trainers = {}
    for g in ("c4", "small"):
        trainers[g] = make_trainer(g, a.seed, a.head, a.budget)
        GAMES_BY_TRAINER[id(trainers[g])] = GAMES[g]
    # one network for both games: the Connect Four trainer's
    trainers["small"].net = trainers["c4"].net
    if mix:
        trainers["small"].optimizer = trainers["c4"].optimizer
    else:
        trainers["small"].optimizer = torch.optim.Adam(
            trainers["c4"].net.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    progress = {"step": 0, "games_in_step": 0, "total_games": {"small": 0, "c4": 0},
                "elapsed": 0.0}
    resumed = state_path.exists()
    if resumed:
        st = torch.load(state_path, weights_only=False)
        for g in ("c4", "small"):
            trainers[g].load_checkpoint(st[g])
        progress = st["progress"]
        if a.extend and progress["step"] >= len(steps):   # reopen a finished single-step run
            progress["step"] = 0
            progress["games_in_step"] = progress["total_games"]["c4"]
        print(f"resumed at {progress}", flush=True)
    elif a.init:
        trainers["c4"].net.load_state_dict(torch.load(a.init, weights_only=True))
        print(f"started from weights {a.init}", flush=True)

    def save():
        st = {g: trainers[g].checkpoint() for g in ("small", "c4")}
        st["progress"] = progress
        tmp = run / "state.ckpt.tmp"
        torch.save(st, tmp)
        tmp.replace(state_path)

    def record(game, extra):
        row = {"name": a.name, "seed": a.seed, "game": game, "step": progress["step"],
               "total_games": dict(progress["total_games"]),
               "elapsed_s": round(progress["elapsed"], 1)}
        row.update(extra)
        with open(log, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def do_score(game):
        t = trainers[game]
        if game == "small":
            return exact_score(t.net)
        return with_fine(t, ladder_score(t, a.workers))

    if not resumed:
        record("start", {"small": exact_score(trainers["small"].net),
                         "c4": with_fine(trainers["c4"], ladder_score(trainers["c4"], a.workers))})

    cyc = 0
    while progress["step"] < len(steps):
        game, target = steps[progress["step"]]
        capfile = a.out / "CAP"   # optional cap on Connect Four games, read every cycle
        if capfile.exists() and not a.no_cap and (game == "c4" or game.startswith(("mix_", "ml_"))):
            target = min(target, int(capfile.read_text().strip()))
        t0 = time.time()
        if ml:
            # a Connect Four cycle, then test the small game exactly; only if it slipped below
            # the trigger, spend blocks of joint steps, testing again after each block
            play_cycle(trainers["c4"], ml["n_c4"], a.workers)
            progress["total_games"]["c4"] += ml["n_c4"]
            progress["games_in_step"] += ml["n_c4"]
            ex_before = exact_score(trainers["small"].net)["exact"]
            blocks = 0
            ex = ex_before
            while (ex < ml["trig"]) if blocks == 0 else (ex < ml["targ"] and blocks < ml["nchk"]):
                repair_steps(trainers["c4"], ml["nst"], rng)
                blocks += 1
                progress["repair_steps"] = progress.get("repair_steps", 0) + ml["nst"]
                ex = exact_score(trainers["small"].net)["exact"]
            ml_info = {"exact_before_repair": round(ex_before, 4), "repair_blocks": blocks,
                       "repair_steps_total": progress.get("repair_steps", 0)}
            scored_games = ["c4"]
        elif mix:
            n_c4, n_small = mix
            play_cycle(trainers["small"], n_small, a.workers)
            progress["total_games"]["small"] += n_small
            play_cycle(trainers["c4"], n_c4, a.workers)
            progress["total_games"]["c4"] += n_c4
            progress["games_in_step"] += n_c4
            scored_games = ["c4", "small"]
        else:
            n = a.small_cycle if game == "small" else a.cycle
            play_cycle(trainers[game], n, a.workers)
            progress["total_games"][game] += n
            progress["games_in_step"] += n
            scored_games = [game]
        progress["elapsed"] += time.time() - t0
        cyc += 1
        out = {}
        if cyc % a.score_every == 0 or progress["games_in_step"] >= target:
            for g in scored_games:
                out[g] = do_score(g)
            # the small game's exact score on the current network, in every cycle:
            # for a network that learned it first this is how much it keeps;
            # for one that never saw it, the baseline
            out.setdefault("small", exact_score(trainers["small"].net))
        elif game == "small":
            out["small"] = do_score("small")
        row = {"cycle_seconds": round(time.time() - t0, 1)}
        if ml:
            row.update(ml_info)
        row.update({f"{g}": v for g, v in out.items()})
        record(game, row)
        done = progress["games_in_step"] >= target
        if game == "small" and a.stop_when and out.get("small", {}).get("exact", 0) >= float(a.stop_when):
            done = True
        if done:
            progress["step"] += 1
            progress["games_in_step"] = 0
            if game == "small":
                # fresh optimiser for the next game: arms differ only in weights
                trainers["c4"].optimizer = torch.optim.Adam(
                    trainers["c4"].net.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
                torch.save(trainers["small"].net.state_dict(), run / "after_small.pt")
        save()
    torch.save(trainers["c4"].net.state_dict(), run / "final.pt")
    from harness.parallel import shutdown_pools
    shutdown_pools()
    print("finished", flush=True)


if __name__ == "__main__":
    main()
