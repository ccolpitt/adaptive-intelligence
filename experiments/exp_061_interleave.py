"""exp-061: one network trained on both games in turns.
    register: python experiments/exp_061_interleave.py register      runs: experiments/games_run.py --plan mix_200_50:1600"""
from _common import DECISION_CRITERIA, Store, register_once
from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-061-interleave-games"
HYPOTHESIS = f"""\
CONTEXT: exp-060 asks whether the small game (4 by 4, three in a row) helps Connect Four.
Its first readings (seed 2) show that plain sequential training forgets the small
game: exact score 0.944 after pre-training, about 0.80 after 200 Connect Four games.
The person asked for the games to be interleaved so that one network plays both.
This run (registered after it started on seed 1, before any of its scores was read)
uses the same fully convolutional network and recipe (search 50 positions per move).
Each round is 50 small-game games then 200 Connect Four games with one optimiser
and one network; the replay buffers are separate per game.

HYPOTHESIS: interleaving keeps the small game and costs Connect Four little.

PREDICTION (one seed, seed 1; the controls are scratch_s1 for Connect Four and the
small-game curve of carry_s1 for the small game at the same number of small-game
games): after 1,600 Connect Four games and 400 small-game games, (a) the Connect
Four ladder score is not more than 0.08 below scratch_s1's at 1,600 games (its
value is 0.244; one ladder score is good to about +-0.05), and (b) the small-game
exact score is at least 0.85 and within 0.05 of the pre-training-only curve at
400 small-game games (0.89 for carry_s1). Refuted if (a) fails or the small-game
score is below 0.85. One seed, so at most 'supported on one seed'.

{DECISION_CRITERIA}"""

def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    register_once(store, experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
        changes="interleave 50 small-game games with 200 Connect Four games per round on one network; seed 1",
        conditions={"task_ref": task.ref, "benchmark_ref": task.benchmark.ref, "seed": 1,
                    "config": {"head_kind": "fcn", "search_budget": 50, "rounds": 8}},
        prior_art=["exp-035-parallel-selfplay", "exp-060-small-game-first"], tags=["swarm-games", "interleave"])

if __name__ == "__main__":
    register()
