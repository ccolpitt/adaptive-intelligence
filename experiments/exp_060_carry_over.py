"""exp-060: does learning the small falling-piece game first make Connect Four cheaper?

    register:  python experiments/exp_060_carry_over.py register
    runs:      experiments/games_run.py (see swarm/agents/games/runs.sh)
"""
from _common import DECISION_CRITERIA, Store, register_once

from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-060-small-game-first"

HYPOTHESIS = f"""\
CONTEXT: The person asked for a simpler game to be learned first and its
neurons reused for Connect Four. Round three's simple learner could not
measure the last step (all arms at noise level after 50,000 games). Here the
search-trained recipe (exp-035's settings, with a search of 50 positions per
move instead of 200 so that runs fit in the time: the same in every arm) is
used on ONE fully convolutional network (head_kind fcn: no weight depends on
the board size; 3 convolution layers of 64 detectors with per-position group
normalisation; every weight is shared between the games). The small game is 4
by 4 with three in a row and falling pieces; its exact score is the share of
all 23,930 reachable positions where the move chosen with no search keeps the
perfect-play result.

HYPOTHESIS: a network trained on the small game until its exact score is at
least 0.95 reaches a given Connect Four yardstick score (the unchanged 168-game
solver ladder, no search) in fewer Connect Four games than the same network
started from random weights. The two arms differ only in their starting
weights (fresh optimiser and empty replay buffer in both).

PREDICTION: over three seeds (1, 2, 3; paired by seed), with the crossing point
defined as the first cycle (200 games) at which the mean of that cycle's and
the previous cycle's ladder score is at least the threshold, the carried arm
crosses 0.10 earlier than the scratch arm on at least 2 of 3 seeds, and the
median games to cross 0.10 is at least 20 percent lower. Same test at 0.20 if
both arms get there within 3,000 Connect Four games. Refuted if the carried arm
is earlier on at most 1 of 3 seeds at 0.10. A tie within one cycle counts as
not earlier. The ladder has 168 games so a single score is good to about
+-0.05; that is why two cycles are averaged.

{DECISION_CRITERIA}"""

def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    register_once(
        store, experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
        changes=("new head_kind fcn (size-independent) + connect_n setting; "
                 "search budget 50; arms: small-game-first vs scratch; seeds 1-3"),
        conditions={"task_ref": task.ref, "benchmark_ref": task.benchmark.ref,
                    "config": {"games_per_cycle": 200, "search_budget": 50,
                               "head_kind": "fcn", "small_game": "4x4, 3 in a row, falling",
                               "pretrain_stop": "exact >= 0.95 on 23,930 positions",
                               "c4_games": 3000, "fast_inference": True},
                    "seed": 1, "seeds": [1, 2, 3]},
        prior_art=["exp-035-parallel-selfplay"],
        tags=["swarm-games", "carry-over"])

if __name__ == "__main__":
    register()
