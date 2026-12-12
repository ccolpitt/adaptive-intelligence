"""exp-040 family: policy-gradient self-play for Connect Four (PPO and A2C).

No search. The network is the same two-headed body as the search-trained
recipe (`PolicyValueNet`): the move head is the policy, the value head is the
baseline. Games are played in batches against a pool of the policy's own
earlier versions (half of them against the current policy itself, in which
case both seats are learned from). The reward is +1 win, -1 loss, 0 draw, at
the end of the game only, unless a shaping arm adds a small extra.

Run (resumable: the same command continues from the last checkpoint):
    taskset -c 3 python -u experiments/exp_040_policy_gradient.py train \
        --method ppo --seed 1 --root DIR --marks 0.25,0.5,1,2,3,4
Scores are written to DIR/scores.jsonl at each mark of *training* CPU time
(core-hours of the training process; time spent scoring is not counted).

Scoring uses the existing version 2 yardstick (`FreshOpeningsLadderBenchmark`):
one call plays the 14 standard openings (the score of record, equal to
version 1) and 120 fresh ones, with the move head alone and no search.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from harness.agents.policy_value import PolicyValueNet  # noqa: E402
from harness.tasks.connect4 import Connect4Env  # noqa: E402

ROWS, COLS = 6, 7


# ---------------------------------------------------------------- shaping
def open_threes_through(board: np.ndarray, r: int, c: int, p: int) -> int:
    """Number of 4-cell windows through (r, c) holding exactly three of p's
    pieces and one empty cell (a three in a row with the fourth cell open)."""
    n = 0
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for k in range(4):  # position of (r,c) inside the window
            r0, c0 = r - k * dr, c - k * dc
            r1, c1 = r0 + 3 * dr, c0 + 3 * dc
            if not (0 <= r0 < ROWS and 0 <= c0 < COLS and 0 <= r1 < ROWS and 0 <= c1 < COLS):
                continue
            mine = empty = 0
            for i in range(4):
                v = board[r0 + i * dr, c0 + i * dc]
                if v == p:
                    mine += 1
                elif v == 0:
                    empty += 1
            if mine == 3 and empty == 1:
                n += 1
    return n


def shaping_reward(kind: str, env: Connect4Env, mover: int) -> float:
    if kind == "none" or env.last_move is None:
        return 0.0
    if kind == "step":
        return -0.01
    if kind == "threat":  # small reward for making a new open three
        r, c = env.last_move
        return 0.05 if open_threes_through(env.board, r, c, mover) > 0 else 0.0
    raise ValueError(kind)


# ---------------------------------------------------------------- rollouts
def masked_logits(logits: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    legal = (obs[:, 0, 0, :] + obs[:, 1, 0, :]) == 0  # top row empty
    return logits.masked_fill(~legal, -1e9)


@torch.inference_mode()
def act(net, obs_batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    obs = torch.from_numpy(obs_batch)
    logits, _ = net(obs)
    probs = F.softmax(masked_logits(logits, obs), dim=1).numpy().astype(np.float64)
    probs /= probs.sum(axis=1, keepdims=True)
    u = rng.random(len(probs))[:, None]
    return (probs.cumsum(axis=1) < u).sum(axis=1).clip(0, COLS - 1)


class RandomNet(torch.nn.Module):
    """Uniform random mover (zero logits), for the 'random opponents' arm."""

    def forward(self, x):
        return torch.zeros(len(x), COLS), torch.zeros(len(x))


def play_games(learner, pool, n_games, rng, shaping, p_self=0.5, k_opp=3, p_random=0.0, random_open=0):
    """Play n_games in lockstep. Returns a list of trajectories, each
    (obs[T,2,6,7], actions[T], rewards[T]) for one learned seat."""
    envs = [Connect4Env() for _ in range(n_games)]
    for e in envs:
        e.reset()
        for _ in range(int(rng.integers(0, random_open + 1)) if random_open else 0):
            e.step(int(rng.choice(e.legal_actions())))  # random opening moves: played, never learned from
    chosen = [pool[i] for i in rng.integers(0, len(pool), size=k_opp)]
    chosen[0] = RandomNet() if p_random > 0 else chosen[0]
    # games meant for the random opponent are those that draw opponent index 0
    # per game: None = self-play (both seats learned), else (opponent net, learner's player id)
    kind = []
    for g in range(n_games):
        if rng.random() < p_self:
            kind.append(None)
        else:
            oi = 0 if rng.random() < p_random else int(rng.integers(1 if p_random > 0 else 0, k_opp))
            kind.append((oi, 1 if rng.random() < 0.5 else -1))
    traj = {}  # (game, player) -> lists
    for g in range(n_games):
        if kind[g] is None:
            for p in (1, -1):
                traj[(g, p)] = ([], [], [])
        else:
            traj[(g, kind[g][1])] = ([], [], [])
    active = list(range(n_games))
    while active:
        groups = {}  # control id -> list of games ; -1 = learner
        for g in active:
            mover = envs[g].current_player
            if kind[g] is None or kind[g][1] == mover:
                groups.setdefault(-1, []).append(g)
            else:
                groups.setdefault(kind[g][0], []).append(g)
        for cid, gs in groups.items():
            net = learner if cid == -1 else chosen[cid]
            obs = np.stack([envs[g].obs() for g in gs])
            acts = act(net, obs, rng)
            for g, o, a in zip(gs, obs, acts):
                env = envs[g]
                mover = env.current_player
                learned = cid == -1
                res = env.step(int(a))
                if learned:
                    t = traj[(g, mover)]
                    t[0].append(o)
                    t[1].append(int(a))
                    t[2].append(shaping_reward(shaping, env, mover))
                if res.done:
                    for (gg, p), t in traj.items():
                        if gg == g and t[2]:
                            z = 0.0 if res.winner == 0 else (1.0 if res.winner == p else -1.0)
                            t[2][-1] += z
        active = [g for g in active if not envs[g].done]
    out = []
    stats = {"games": n_games, "plies": 0, "wins_vs_pool": 0, "games_vs_pool": 0}
    for g in range(n_games):
        stats["plies"] += int(envs[g].board.astype(bool).sum())
        if kind[g] is not None:
            stats["games_vs_pool"] += 1
            stats["wins_vs_pool"] += int(envs[g].winner == kind[g][1])
    for (g, p), t in traj.items():
        if t[0]:
            out.append((np.stack(t[0]), np.array(t[1]), np.array(t[2], dtype=np.float32)))
    return out, stats


# ---------------------------------------------------------------- update
def refresh_batchnorm(net, obs: torch.Tensor):
    """Let BatchNorm's running statistics follow the data, then freeze them,
    so the update's ratio is exactly 1 at its first step."""
    net.train()
    with torch.no_grad():
        for i in range(0, len(obs), 512):
            net(obs[i:i + 512])
    net.eval()


def gae(values, rewards, gamma, lam):
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        nxt = values[t + 1] if t + 1 < len(rewards) else 0.0
        delta = rewards[t] + gamma * nxt - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv


def update(net, opt, trajs, args):
    obs = torch.from_numpy(np.concatenate([t[0] for t in trajs])).float()
    act_ = torch.from_numpy(np.concatenate([t[1] for t in trajs])).long()
    refresh_batchnorm(net, obs)
    with torch.no_grad():
        lg, v = net(obs)
        old_logp = F.log_softmax(masked_logits(lg, obs), 1).gather(1, act_[:, None])[:, 0]
        v_np = v.numpy()
    advs, rets, i = [], [], 0
    for o, a, r in trajs:
        n = len(a)
        adv = gae(v_np[i:i + n], r, args.gamma, args.lam)
        advs.append(adv)
        rets.append(adv + v_np[i:i + n])
        i += n
    adv = torch.from_numpy(np.concatenate(advs)).float()
    ret = torch.from_numpy(np.concatenate(rets)).float().clamp(-1, 1)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = len(act_)
    info = {}
    for _ in range(args.epochs):
        perm = torch.randperm(n)
        mb = n if args.minibatch <= 0 else args.minibatch
        for s in range(0, n, mb):
            idx = perm[s:s + mb]
            lg, v = net(obs[idx])
            lp_all = F.log_softmax(masked_logits(lg, obs[idx]), 1)
            logp = lp_all.gather(1, act_[idx][:, None])[:, 0]
            ratio = (logp - old_logp[idx]).exp()
            if args.method == "ppo":
                pl = -torch.min(ratio * adv[idx],
                                ratio.clamp(1 - args.clip, 1 + args.clip) * adv[idx]).mean()
            else:
                pl = -(logp * adv[idx]).mean()
            vl = F.mse_loss(v, ret[idx])
            ent = -(lp_all.exp() * lp_all.clamp(min=-30)).sum(1).mean()
            loss = pl + args.vf * vl - args.ent * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            info = {"pl": round(pl.item(), 4), "vl": round(vl.item(), 4), "ent": round(ent.item(), 3)}
    return n, info


# ---------------------------------------------------------------- scoring
def score_net(net, tactic_games=400):
    from harness.tactical_probe import probe_off_distribution
    from harness.tasks.connect4_ladder_v2 import FreshOpeningsLadderBenchmark
    net.eval()

    def q(obs):
        with torch.inference_mode():
            lg, _ = net(torch.from_numpy(obs).float().unsqueeze(0))
            return lg.squeeze(0).numpy()

    t0 = time.time()
    res = FreshOpeningsLadderBenchmark().score(q)
    d = res.detail
    tb = probe_off_distribution(q, games=tactic_games, seed=0)
    return {"fresh": res.score, "standard": d["standard_score"],
            "fresh_two": d["fresh_two_move_score"], "fresh_three": d["fresh_three_move_score"],
            "per_rung_fresh": d["per_rung"], "per_rung_standard": d["standard_per_rung"],
            "take_rate": tb.take_rate(), "block_rate": tb.block_rate(),
            "score_seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- train
def new_net():
    return PolicyValueNet(ROWS, COLS, COLS, 64, 128, 3)


def frozen_copy(net):
    c = copy.deepcopy(net)
    c.eval()
    for p in c.parameters():
        p.requires_grad_(False)
    return c


def train(args):
    torch.set_num_threads(1)
    if args.flush_denormals:
        torch.set_flush_denormal(True)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    ck = root / "latest.ckpt"
    marks = [float(m) for m in args.marks.split(",")]
    net = new_net()
    if args.init_from:
        sd = torch.load(args.init_from, map_location="cpu")
        net.load_state_dict(sd["net"] if "net" in sd else sd)
    if args.soft_init and not args.init_from and not (root / "latest.ckpt").exists():
        with torch.no_grad():  # start with a near-uniform move head instead of a confident random one
            net.policy_out.weight.mul_(0.01)
            net.policy_out.bias.zero_()
    net.eval()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    state = {"cpu": 0.0, "iters": 0, "games": 0, "plies": 0, "marks_done": [], "pool": [], "rng": None}
    if ck.exists():
        s = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(s["net"])
        opt.load_state_dict(s["opt"])
        state = s["state"]
        print(f"resumed at {state['cpu']/3600:.3f} core-h, iter {state['iters']}", flush=True)
    random.seed(args.seed + state["iters"])
    torch.manual_seed(args.seed + state["iters"])
    rng = np.random.default_rng(args.seed * 1000 + state["iters"])
    pool = [frozen_copy(_load_into(new_net(), sd)) for sd in state["pool"]]
    if not pool:
        pool = [frozen_copy(net)]
    last_save = time.time()
    t_start = time.process_time() - state["cpu"]
    while True:
        cpu = time.process_time() - t_start
        state["cpu"] = cpu
        due = [m for m in marks if cpu >= m * 3600 and m not in state["marks_done"]]
        if due or cpu >= args.max_hours * 3600:
            for m in due:
                tag = f"{m:g}"
                torch.save(net.state_dict(), root / f"milestone-{tag}h.pt")
                r = score_net(net)
                r.update({"method": args.method, "shaping": args.shaping, "seed": args.seed,
                          "core_hours": round(cpu / 3600, 4), "mark": m, "games": state["games"],
                          "iters": state["iters"], "init_from": args.init_from})
                with open(root / "scores.jsonl", "a") as f:
                    f.write(json.dumps(r) + "\n")
                print("SCORE", json.dumps({k: r[k] for k in ("mark", "standard", "fresh", "take_rate", "block_rate")}), flush=True)
                state["marks_done"].append(m)
                t_start = time.process_time() - cpu  # scoring time is not training time
            _save(ck, net, opt, state, pool)
            if cpu >= args.max_hours * 3600:
                break
        trajs, st = play_games(net, pool, args.games, rng, args.shaping, p_self=args.p_self, p_random=args.p_random, random_open=args.random_open)
        n, info = update(net, opt, trajs, args)
        state["iters"] += 1
        state["games"] += args.games
        state["plies"] += st["plies"]
        if state["iters"] % args.snap_every == 0:
            pool.append(frozen_copy(net))
            if len(pool) > args.pool_max:
                del pool[1 + int(rng.integers(0, len(pool) - 2))]  # keep the oldest and the newest
        if state["iters"] % 20 == 0:
            print(f"it {state['iters']} games {state['games']} cpu {cpu/3600:.3f}h samples {n} "
                  f"vs_pool_win {st['wins_vs_pool']}/{st['games_vs_pool']} {info}", flush=True)
        if time.time() - last_save > 300:
            _save(ck, net, opt, state, pool)
            last_save = time.time()
            t_start = time.process_time() - state["cpu"]  # saving is not training time either


def _load_into(net, sd):
    net.load_state_dict(sd)
    return net


def _save(path, net, opt, state, pool):
    state = dict(state)
    state["pool"] = [p.state_dict() for p in pool]
    tmp = str(path) + ".tmp"
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "state": state}, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--method", choices=["ppo", "a2c"], required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--root", required=True)
    t.add_argument("--marks", default="0.25,0.5,1,2,3,4")
    t.add_argument("--max-hours", type=float, default=4.0)
    t.add_argument("--shaping", choices=["none", "step", "threat"], default="none")
    t.add_argument("--init-from", default=None)
    t.add_argument("--games", type=int, default=None)
    t.add_argument("--lr", type=float, default=None)
    t.add_argument("--epochs", type=int, default=None)
    t.add_argument("--minibatch", type=int, default=None)
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--ent", type=float, default=0.01)
    t.add_argument("--vf", type=float, default=0.5)
    t.add_argument("--gamma", type=float, default=0.99)
    t.add_argument("--lam", type=float, default=0.95)
    t.add_argument("--snap-every", type=int, default=10)
    t.add_argument("--pool-max", type=int, default=20)
    t.add_argument("--flush-denormals", action="store_true")
    t.add_argument("--soft-init", action="store_true")
    t.add_argument("--random-open", type=int, default=0, help="each game starts with 0..N random moves")
    t.add_argument("--p-self", type=float, default=0.5)
    t.add_argument("--p-random", type=float, default=0.0, help="share of pool games played against a uniform random mover")
    a = ap.parse_args()
    d = {"ppo": dict(games=64, lr=3e-4, epochs=4, minibatch=256),
         "a2c": dict(games=32, lr=5e-4, epochs=1, minibatch=0)}[a.method]
    for k, v in d.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    train(a)


if __name__ == "__main__":
    main()
