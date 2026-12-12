"""Spreading independent games over several processes, for speed only.

A training cycle spends most of its time on games that do not depend on each
other: the scoring games against the solver ladder, and (separately) the
self-play games. This module runs them in worker processes. Nothing here
changes what is scored, searched or trained, and every piece is off unless
the cycle's settings turn it on.

Scoring is exactly reproducible: each ladder rung is played from the same
fixed openings by a deterministic policy against a deterministic solver, so
the rungs can be played in separate processes and the result is identical to
the one-process result, number for number. ``tests/test_parallel.py`` checks
that.

Workers are started with ``spawn`` (a fresh interpreter), not ``fork``, because
forking a process that has already run multi-threaded torch code can hang. They
use one thread each: a single-position look at a small network gains nothing
from more (measured: 1, 2, 3 threads give 1.0x, 1.2x, 1.3x on self-play).
"""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional

import numpy as np
import torch

_POOLS: Dict[tuple, ProcessPoolExecutor] = {}


def _init_worker(flush_denormals: bool) -> None:
    torch.set_num_threads(1)
    if flush_denormals:
        torch.set_flush_denormal(True)


def get_pool(workers: int) -> ProcessPoolExecutor:
    """One long-lived pool per size, so interpreters and torch are loaded once
    per run and not once per cycle. Workers copy the parent's denormal setting
    (see flush_denormals in harness/cycle_loop.py)."""
    flush = _FLUSH[0]
    key = (workers, flush)
    pool = _POOLS.get(key)
    if pool is None:
        pool = ProcessPoolExecutor(max_workers=workers,
                                   mp_context=mp.get_context("spawn"),
                                   initializer=_init_worker, initargs=(flush,))
        _POOLS[key] = pool
    return pool


# Whether this process flushes denormals (torch cannot report it).
_FLUSH = [False]


def set_flush_denormals(on: bool) -> None:
    torch.set_flush_denormal(on)
    _FLUSH[0] = on


def shutdown_pools() -> None:
    for pool in _POOLS.values():
        pool.shutdown(wait=True, cancel_futures=True)
    _POOLS.clear()


# ---------------------------------------------------------------------------
# what a worker needs to rebuild the policy: shape and weights, as plain data
# ---------------------------------------------------------------------------


def net_spec(trainer) -> Dict:
    """The trainer's network as plain data a worker can rebuild."""
    return {
        "shape": (trainer.rows, trainer.cols, trainer.n_actions,
                  trainer.cfg.channels, trainer.cfg.hidden, trainer.cfg.conv_layers),
        "head_kind": trainer.cfg.head_kind,
        "state": {k: v.detach().cpu().clone()
                  for k, v in trainer.net.state_dict().items()},
    }


def _build_pv(spec: Dict):
    """The same network as (move scores, position value), answered from memory
    for a position already looked at."""
    from .agents.policy_value import PolicyValueNet

    rows, cols, n_actions, channels, hidden, conv_layers = spec["shape"]
    net = PolicyValueNet(rows, cols, n_actions, channels, hidden, conv_layers,
                         spec.get("head_kind", "dense"))
    net.load_state_dict(spec["state"])
    net.eval()
    seen: Dict[bytes, tuple] = {}

    def pv(obs: np.ndarray):
        key = obs.tobytes()
        hit = seen.get(key)
        if hit is not None:
            return hit[0].copy(), hit[1]
        with torch.inference_mode():
            logits, value = net(torch.from_numpy(obs).float().unsqueeze(0))
            out = (logits.squeeze(0).numpy(), float(value.item()))
        if len(seen) >= 400_000:
            seen.clear()
        seen[key] = (out[0].copy(), out[1])
        return out
    return pv


def _build_q(spec: Dict):
    from .agents.policy_value import PolicyValueNet

    rows, cols, n_actions, channels, hidden, conv_layers = spec["shape"]
    net = PolicyValueNet(rows, cols, n_actions, channels, hidden, conv_layers,
                         spec.get("head_kind", "dense"))
    net.load_state_dict(spec["state"])
    net.eval()

    # The weights are fixed for the whole job, and the same positions come up
    # again and again across the scoring games, so a position already looked at
    # is answered from memory (same network, same input, same answer).
    seen: Dict[bytes, np.ndarray] = {}

    def q(obs: np.ndarray) -> np.ndarray:
        key = obs.tobytes()
        hit = seen.get(key)
        if hit is not None:
            return hit.copy()
        with torch.inference_mode():
            logits, _ = net(torch.from_numpy(obs).float().unsqueeze(0))
            out = logits.squeeze(0).numpy()
        if len(seen) >= 400_000:
            seen.clear()
        seen[key] = out.copy()
        return out
    return q


# ---------------------------------------------------------------------------
# the solver ladder, one rung per job
# ---------------------------------------------------------------------------


def _score_rung(job):
    spec, depth, budget, seed, two_head = job
    from .budgeted_search import make_search, make_two_head_search
    from .tasks.connect4_ladder import SolverLadderBenchmark

    q = _build_q(spec)
    if budget > 0 and two_head:
        rows, cols, n_actions = spec["shape"][:3]
        q = make_two_head_search(_build_pv(spec), budget, n_actions=n_actions,
                                 rows=rows, cols=cols, seed=seed)
    elif budget > 0:
        rows, cols, n_actions = spec["shape"][:3]
        q = make_search(q, budget=budget, spend_rule="puct", n_actions=n_actions,
                        rows=rows, cols=cols, dirichlet_noise=0.0, seed=seed)
    result = SolverLadderBenchmark(depth, depth).score(q)
    # With a single rung the aggregate IS that rung's unrounded score.
    return depth, result.score


def score_ladders(task, trainer, workers: int, budgets=(0,), seed: int = 0,
                  two_head: bool = False):
    """The same results as ``task.benchmark.score(q)`` for each budget in
    ``budgets``, where ``q`` is the trainer's policy (with a search of that many
    positions on top when the budget is above zero). Every rung of every
    ladder is one job, and all jobs share one pool, so a slow rung of one
    ladder overlaps with the other ladder's rungs. Returns one
    BenchmarkResult per budget, in order."""
    from .interfaces import BenchmarkResult
    from .tasks.connect4_ladder import MASTERY_PER_RUNG

    bench = task.benchmark
    spec = net_spec(trainer)
    pool = get_pool(workers)
    # Searching rungs first (they cost most), and deepest first within each.
    jobs = [(spec, d, b, seed, two_head) for b in sorted(budgets, reverse=True)
            for d in sorted(bench.rungs, reverse=True)]
    done = {(job[2], d): v for job, (d, v) in zip(jobs, pool.map(_score_rung, jobs))}

    results = []
    for b in budgets:
        per_rung = {d: done[(b, d)] for d in bench.rungs}
        # Recombined exactly as SolverLadderBenchmark.score does it.
        aggregate = float(np.mean(list(per_rung.values())))
        frontier = next((d for d in bench.rungs if per_rung[d] < MASTERY_PER_RUNG),
                        bench.rungs[-1] + 1)
        results.append(BenchmarkResult(
            benchmark_ref=bench.ref,
            score=aggregate,
            detail={
                "per_rung": {str(d): round(v, 4) for d, v in per_rung.items()},
                "frontier_depth": frontier,
                "games_per_rung": bench.games_per_rung,
                "games_total": bench.games_total,
                "mastery_per_rung": MASTERY_PER_RUNG,
            },
        ))
    return results


def score_ladder(task, trainer, workers: int, budget: int = 0, seed: int = 0,
                 two_head: bool = False):
    """One ladder; see score_ladders."""
    return score_ladders(task, trainer, workers, budgets=(budget,), seed=seed, two_head=two_head)[0]


# ---------------------------------------------------------------------------
# self-play in processes
# ---------------------------------------------------------------------------
#
# This one is NOT the same as the one-process loop, and is off unless asked for.
# In the one-process loop the network takes its training steps after every game,
# so each game is played by a network that has learned from all the games before
# it. When several games are played at once they all start from the same
# network: of every group of ``workers`` games, the second is played without the
# training steps that the first one earned, and the third without those of the
# first two. The weights a game is played with are at most ``workers - 1`` games
# (4 training steps each) out of date, against 200 games and 800 steps in a
# cycle. Everything else is unchanged: the same search, the same targets, the
# same buffer, the same 4 training steps after each game, in game order.


def _play_job(job):
    """Play one self-play game with the given weights and return what it
    produced, without training."""
    spec, cfg_fields, seed, games_done, opponent = job
    from .agents.policy_value import PolicyValueConfig, PolicyValueNet, PolicyValueTrainer
    from .tasks.connect4 import Connect4Env

    rows, cols, n_actions = spec["shape"][:3]
    cfg = PolicyValueConfig(**{**cfg_fields, "seed": seed, "train_steps_per_game": 0,
                               "fast_inference": True})
    trainer = PolicyValueTrainer(rows, cols, n_actions, cfg)
    trainer.net.load_state_dict(spec["state"])
    trainer.games_done = games_done  # decides which side the learner plays against a fixed opponent
    opponent_act = None
    if opponent is not None:
        from .scripted_opponents import OneStepWinOpponent, RandomOpponent
        opponent_act = {"tactic": OneStepWinOpponent, "random": RandomOpponent}[opponent[0]](
            seed=opponent[1]).act
    env = Connect4Env(rows=rows, cols=cols, connect_n=cfg.connect_n)
    stats = trainer.play_game(env, opponent_act=opponent_act)
    entries = list(trainer.buffer)
    step = 2 if cfg.mirror_augmentation else 1
    return {
        "entries": entries,
        "observations": [e[0].tobytes() for e in entries[::step]],  # for the unique-position count
        "moves": stats.moves, "winner": stats.winner,
        "learner_result": stats.learner_result,
        "search_states": stats.search_states, "cache_hits": stats.search_cache_hits,
        "deepest": stats.deepest, "search_moves": trainer.search_moves,
    }


def play_games_in_processes(trainer, count: int, workers: int, opponents=None) -> List[Dict]:
    """Play ``count`` self-play games at once from the trainer's current
    weights, then take them in order exactly as the one-process loop would:
    add each game's positions to the buffer and take the training steps that
    follow it. Returns one dict per game, shaped like the one-process loop's
    per-game numbers."""
    pool = get_pool(workers)
    spec = net_spec(trainer)
    cfg_fields = {k: v for k, v in trainer.cfg.__dict__.items()}
    jobs = []
    for i in range(count):
        seed = int(trainer.rng.integers(2 ** 31 - 1))
        jobs.append((spec, cfg_fields, seed, trainer.games_done + i,
                     opponents[i] if opponents else None))
    played = list(pool.map(_play_job, jobs))

    out = []
    for game in played:
        for raw in game["observations"]:
            trainer.unique_states_seen.add(hash(raw))
        trainer.search_moves += game["search_moves"]
        trainer.search_states_examined += game["search_states"]
        trainer.search_cache_hits += game["cache_hits"]
        trainer.search_deepest = max(trainer.search_deepest, game["deepest"])
        for entry in game["entries"]:
            trainer.buffer.append(entry)
        trainer.games_done += 1
        losses, grads, vabs, deltas, plosses, vlosses = [], [], [], [], [], []
        for _ in range(trainer.cfg.train_steps_per_game):
            r = trainer._train_step()
            if r is not None:
                plosses.append(r[0]); vlosses.append(r[1]); losses.append(r[2])
                grads.append(r[3]); vabs.append(r[4]); deltas.append(r[5])
        mean = lambda xs: float(np.mean(xs)) if xs else None
        out.append({
            "loss": mean(losses), "policy_loss": mean(plosses), "value_loss": mean(vlosses),
            "grad_norm": mean(grads), "q_mean_abs": mean(vabs),
            "result": game["learner_result"], "winner": game["winner"],
            "search_states": game["search_states"],
            "moves": game["moves"], "weight_delta": mean(deltas),
            "unique_states": len(trainer.unique_states_seen),
        })
    return out
