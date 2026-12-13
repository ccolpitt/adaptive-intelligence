"""exp-065: three games on one network (tic-tac-toe, then the falling-piece small game, then Connect Four).
    register: python experiments/exp_065_three_games.py register
    run: experiments/games_three.py --seed 1 --out DIR --c4-games 800"""
from _common import DECISION_CRITERIA, Store, register_once
from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-065-three-games-one-network"
HYPOTHESIS = f"""\
CONTEXT: exp-060 to 064 put two games on one network. The brief asks for tic-tac-toe (3 by 3, a piece goes
in any empty cell) as a first game, so that three games share every weight. The only per-game things are the
board size and, for tic-tac-toe, reading the move preference per cell instead of per column (same
1-by-1 convolution, no new weights).

HYPOTHESIS: one network of fixed size can hold all three games, with tic-tac-toe and the small game each
kept above 0.90 exact score (share of all reachable positions where the no-search move keeps the
perfect-play result) while Connect Four trains.

SCHEDULE (one seed, seed 1, search 50): (1) tic-tac-toe learned from the exact solver's answers (not self-play;
declared) until its exact score is 0.99 or 2,000 steps; (2) the small game by self-play, 100-game cycles, until
its exact score is 0.90 or 1,500 games, repairing tic-tac-toe (30-step blocks of joint steps, up to 6) when it is
below 0.95; (3) Connect Four by self-play, 800 games in 200-game cycles, repairing both earlier games when below 0.93.

PREDICTION: at 800 Connect Four games, tic-tac-toe exact >= 0.90 and small game exact >= 0.90, and the Connect
Four ladder score is not more than 0.08 below the plain from-nothing run of seed 1 (scratch_s1) at 800 games.
Refuted if any of the three fails. One seed, so at most 'supported on one seed'.

{DECISION_CRITERIA}"""


def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    register_once(store, experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
        changes="three games on one network: tic-tac-toe, then small game, then Connect Four, with repairs",
        conditions={"task_ref": task.ref, "benchmark_ref": task.benchmark.ref, "seed": 1,
                    "config": {"head_kind": "fcn", "search_budget": 50}},
        prior_art=["exp-063-mixed-lessons-games"], tags=["swarm-games", "three-games"])


if __name__ == "__main__":
    register()
