"""connect4-benchmark@v2: the solver ladder, scored on openings no selection step sees.

A NEW benchmark, in its own file. ``connect4_ladder.py`` (version 1) is untouched
and every score recorded under it keeps its meaning. This one changes one thing:
which games are played. Same Connect 4, same solver opponents (depths 1 to 6),
same win = 1, draw = 0.5, loss = 0, the same single look and no search.

Games. Version 1 plays 14 fixed openings (7 of one move, 7 of two moves), twice
each (once per seat), against six solvers: 168 games. A policy that is picked
for scoring well on those 14 openings carries the luck of the pick (the
champion's 0.705 is the best of 220 tries and falls to about 0.66 elsewhere).
Version 2 plays three groups of openings:

  standard          the 14 openings of version 1, in version 1's order,
                    reported for continuity with every older score. Anything
                    chosen by its score here can be flattered.
  fresh two-move    the 42 two-move openings that are not in version 1: every
                    one of them, so there is no sampling.
  fresh three-move  78 three-move openings drawn once with seed 20261212 from
                    the 343 possible, after removing the 158 that the sizing
                    probe looked at. Frozen below.

The headline is the score on the 120 fresh openings (1,440 games). The
standard 14 (168 games) are scored in the same call and reported beside it.
Nothing that chooses between policies may read the fresh groups: promotion,
picking a champion, picking a checkpoint or a setting. If a group is used to
choose, it is spent and a new group must be drawn (see the definition file).

Deterministic play means one (opening, seat, solver depth) is exactly one game,
so the number of games is the number of openings, and only more openings buy
precision. How many are needed is in the definition file.

Order is part of the definition: for each solver depth one solver object plays
all games and keeps its table of positions between games, standard group first
and in version 1's order, so the standard score equals the version 1 score to
the last digit.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..interfaces import Benchmark, BenchmarkResult, QFunction
from .connect4_ladder import MASTERY_PER_RUNG, MAX_RUNG, MIN_RUNG, SolverLadderBenchmark, _fixed_openings
from .connect4_solver import Connect4Solver

DRAW_SEED = 20261212

FRESH_THREE_MOVE: Tuple[Tuple[int, ...], ...] = (
    (0, 0, 1), (0, 0, 3), (0, 1, 0), (0, 1, 1), (0, 1, 6), (0, 2, 0),
    (0, 2, 4), (0, 3, 1), (0, 3, 5), (0, 4, 1), (0, 4, 6), (1, 0, 5),
    (1, 1, 1), (1, 1, 6), (1, 2, 4), (1, 3, 6), (1, 4, 3), (1, 4, 4),
    (1, 5, 1), (1, 5, 4), (1, 5, 6), (1, 6, 0), (1, 6, 3), (2, 0, 0),
    (2, 0, 3), (2, 1, 3), (2, 2, 2), (2, 3, 3), (2, 4, 5), (2, 4, 6),
    (2, 5, 0), (2, 5, 4), (2, 6, 5), (2, 6, 6), (3, 0, 0), (3, 0, 2),
    (3, 2, 0), (3, 2, 1), (3, 2, 5), (3, 3, 1), (3, 3, 3), (3, 3, 5),
    (3, 4, 0), (3, 4, 1), (3, 4, 2), (3, 4, 3), (3, 5, 6), (3, 6, 1),
    (3, 6, 2), (3, 6, 4), (4, 0, 4), (4, 1, 2), (4, 2, 2), (4, 2, 5),
    (4, 3, 0), (4, 3, 3), (4, 5, 5), (4, 5, 6), (4, 6, 3), (4, 6, 5),
    (5, 0, 1), (5, 0, 5), (5, 1, 1), (5, 1, 5), (5, 2, 0), (5, 3, 4),
    (5, 6, 3), (6, 0, 2), (6, 0, 5), (6, 2, 5), (6, 2, 6), (6, 3, 1),
    (6, 4, 3), (6, 5, 3), (6, 6, 0), (6, 6, 1), (6, 6, 2), (6, 6, 6),
)


def fresh_two_move() -> List[Tuple[int, ...]]:
    standard = set(_fixed_openings())
    return [(a, b) for a in range(7) for b in range(7) if (a, b) not in standard]


class FreshOpeningsLadderBenchmark(Benchmark):
    benchmark_id = "connect4-benchmark"
    version = 2

    def __init__(self, min_rung: int = MIN_RUNG, max_rung: int = MAX_RUNG):
        self.rungs = list(range(min_rung, max_rung + 1))
        self.standard = list(_fixed_openings())
        self.fresh_two = fresh_two_move()
        self.fresh_three = list(FRESH_THREE_MOVE)

    @property
    def fresh(self) -> List[Tuple[int, ...]]:
        return self.fresh_two + self.fresh_three

    @property
    def games_total(self) -> int:
        return 2 * (len(self.standard) + len(self.fresh)) * len(self.rungs)

    @property
    def fresh_games_total(self) -> int:
        return 2 * len(self.fresh) * len(self.rungs)

    def game_scores(self, q_function: QFunction) -> Dict[str, np.ndarray]:
        """Score of every game: arrays shaped [rung, opening, seat] for the
        standard and the fresh groups (seat 0 = policy moves first)."""
        play = SolverLadderBenchmark._play
        groups = {"standard": self.standard, "fresh": self.fresh}
        out = {k: np.zeros((len(self.rungs), len(v), 2)) for k, v in groups.items()}
        for ri, depth in enumerate(self.rungs):
            solver = Connect4Solver(max_depth=depth)  # one table per rung, as in version 1
            for name, openings in groups.items():
                # version 1 plays every opening as first player, then every opening as second
                for si, first in enumerate((True, False)):
                    for oi, opening in enumerate(openings):
                        winner = play(q_function, solver, opening, first)
                        out[name][ri, oi, si] = (0.5 if winner == 0
                                                 else 1.0 if (winner == 1) == first else 0.0)
        return out

    def score(self, q_function: QFunction) -> BenchmarkResult:
        g = self.game_scores(q_function)
        fresh, std = g["fresh"], g["standard"]
        n2 = len(self.fresh_two)
        per_rung = {d: float(fresh[i].mean()) for i, d in enumerate(self.rungs)}
        frontier = next((d for d in self.rungs if per_rung[d] < MASTERY_PER_RUNG), self.rungs[-1] + 1)
        per_opening = fresh.mean(axis=(0, 2))
        return BenchmarkResult(
            benchmark_ref=self.ref,
            score=float(np.mean(list(per_rung.values()))),
            detail={
                "per_rung": {str(d): round(s, 4) for d, s in per_rung.items()},
                "frontier_depth": frontier,
                "games_total": self.fresh_games_total,
                "standard_score": float(std.mean()),
                "standard_per_rung": {str(d): round(float(std[i].mean()), 4) for i, d in enumerate(self.rungs)},
                "fresh_two_move_score": float(fresh[:, :n2].mean()),
                "fresh_three_move_score": float(fresh[:, n2:].mean()),
                "per_opening_fresh": [round(float(x), 4) for x in per_opening],
                "mastery_per_rung": MASTERY_PER_RUNG,
                "headline": "fresh",
            },
        )
