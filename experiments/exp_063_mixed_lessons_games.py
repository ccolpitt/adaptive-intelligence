"""exp-063 and exp-064: mixed lessons for the two games, and whether the head start becomes a saving.
    register: python experiments/exp_063_mixed_lessons_games.py register
    runs: experiments/games_run.py --init runs/carry_sN/after_small.pt --plan ml_200_93_95_30_6:3200 --seed N --budget 50"""
from _common import DECISION_CRITERIA, Store, register_once
from harness.tasks.connect4_ladder import Connect4LadderTask

ID63 = "exp-063-mixed-lessons-games"
ID64 = "exp-064-head-start-saving"
H63 = f"""\
CONTEXT: exp-061/062 train the small game (4 by 4, three in a row, pieces fall) with a fixed share
of games (50 per 200 Connect Four games) and keep it at about 0.83 exact score. Round four's
open-weights agent found that on small logic tasks the best cure for forgetting at fixed size is
'mixed lessons': test the old tasks often, and train them together with the new one only when they
slip, on what they now get wrong.

HYPOTHESIS: the same rule keeps the small game above 0.90 on every test, at no cost to Connect Four.

SCHEDULE ('ml_200_93_95_30_6'): start from the network that learned the small game first (carry_sN's
after_small.pt, exact 0.92 to 0.94). Repeat: 200 Connect Four self-play games; test the small game's
exact score (share of all 23,930 reachable positions where the no-search move keeps the perfect-play
result; takes seconds). If it is below 0.93, run blocks of 30 joint optimiser steps (each step: one
normal Connect Four batch plus 64 of the small-game positions the network currently gets wrong, with the
exact solver's answer as target) and test again after each block, stopping at 0.95 or after 6 blocks.
The small game uses NO extra self-play games; the repairs use the exact solver as teacher, which is
more information than self-play gives (declared). Search 50 positions per move, fcn head.

PREDICTION (seeds 1, 2, 3; to 3,200 Connect Four games): (a) on every seed the small-game exact score
after every 200-game cycle (after repair) is at least 0.90; (b) the Connect Four ladder score at
1,600 games is not more than 0.08 below the plain carried run of the same seed (carry_s1..3, exp-060)
on any seed; (c) the repair uses fewer than 40 percent as many optimiser steps as the Connect Four
training itself (4 steps per game). Refuted if (a) or (b) fails on any seed.

{DECISION_CRITERIA}"""
H64 = f"""\
CONTEXT: exp-060 found that learning the small game first gave an early head start in Connect Four
(median 400 against 800 games to reach 0.10 on the 168-game ladder; 1,200 against 1,600 to 0.20) that was
gone by 2,400 games, and the 3,000 small-game games of pre-training cost about as much as the games saved.

HYPOTHESIS: with the small game kept by mixed lessons (exp-063), the head start becomes a saving only if
it lasts; if the carried runs are not ahead at 3,200 Connect Four games counting every game played, the
head start is not worth its price.

PREDICTION (seeds 1, 2, 3; carried runs of exp-063 against the plain from-nothing runs scratch_s1..3
extended to 3,200 games): at 3,200 Connect Four games the median carried ladder score is not higher than
the median from-nothing score by more than 0.03 (the head start is gone), and in games counting small and
large the carried runs reach the ladder score 0.20 later than from-nothing on at least 2 of 3 seeds.
Refuted if the median carried score at 3,200 is higher by more than 0.03 or carried reaches 0.20 first,
counting all games, on 2 of 3 seeds. Finer yardstick (win rate vs depth-1 and depth-2 solvers) is reported
beside it and is not part of the verdict.

{DECISION_CRITERIA}"""

def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    for eid, h, ch in ((ID63, H63, "mixed lessons for the small game during Connect Four training"),
                       (ID64, H64, "carried (mixed lessons) vs from-nothing at 3,200 games, all games counted")):
        register_once(store, experiment_id=eid, hypothesis=h, changes=ch,
            conditions={"task_ref": task.ref, "benchmark_ref": task.benchmark.ref, "seed": 1, "seeds": [1, 2, 3],
                        "config": {"head_kind": "fcn", "search_budget": 50}},
            prior_art=["exp-060-small-game-first", "exp-061-interleave-games"], tags=["swarm-games"])

if __name__ == "__main__":
    register()
