"""A finer early-learning yardstick for Connect Four (new in round five; it does not
change the 168-game ladder `connect4_ladder.py`, which is untouched).

The policy (no search, greedy) plays the solvers that look 1 move and 2 moves ahead
(`Connect4Solver(max_depth=1|2)`), from FIXED random openings: `n_openings` openings
of `opening_plies` random legal moves each (seed fixed below), each played from both
sides. With 200 openings that is 400 games per solver. Score per solver =
(wins + 0.5 draws) / games. The standard error of one score is about 0.025.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .connect4 import Connect4Env
from .connect4_solver import Connect4Solver

FINE_SEED = 20261212


def fine_openings(n: int = 200, plies: int = 3) -> List[List[int]]:
    rng = np.random.default_rng(FINE_SEED)
    out = []
    while len(out) < n:
        env = Connect4Env()
        env.reset()
        seq = []
        for _ in range(plies):
            col = int(rng.choice(env.legal_actions()))
            env.step(col)
            seq.append(col)
            if env.done:
                break
        if not env.done:
            out.append(seq)
    return out


def fine_score(q_function, depths=(1, 2), n_openings: int = 200, plies: int = 3) -> Dict[str, float]:
    openings = fine_openings(n_openings, plies)
    res = {}
    for depth in depths:
        solver = Connect4Solver(max_depth=depth)
        score = 0.0
        games = 0
        for policy_is_p1 in (True, False):
            for op in openings:
                env = Connect4Env()
                env.reset()
                for c in op:
                    env.step(c)
                while not env.done:
                    legal = env.legal_actions()
                    if (env.current_player == 1) == policy_is_p1:
                        q = q_function(env.obs())
                        m = np.full(env.cols, -np.inf)
                        m[legal] = q[legal]
                        env.step(int(np.argmax(m)))
                    else:
                        env.step(solver.best_move(env.board, env.current_player))
                if env.winner == 0:
                    score += 0.5
                elif (env.winner == 1) == policy_is_p1:
                    score += 1.0
                games += 1
        res[f"d{depth}"] = round(score / games, 4)
    return res
