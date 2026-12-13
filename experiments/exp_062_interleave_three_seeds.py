"""exp-062: the interleave result of exp-061 repeated on seeds 2 and 3 (seed 1 is exp-061's run).
    register: python experiments/exp_062_interleave_three_seeds.py register
    runs: experiments/games_run.py --plan mix_200_50:1600 --seed 2 (and 3) --budget 50"""
from _common import DECISION_CRITERIA, Store, register_once
from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-062-interleave-three-seeds"
HYPOTHESIS = f"""\
CONTEXT: exp-061 (one seed) found that training one network on 50 small-game games
(4 by 4 board, three in a row, pieces fall) per 200 Connect Four games left Connect Four
unhurt (ladder 0.259 against 0.244 from nothing at 1,600 games) but held the small game at only
0.833 exact score (share of all 23,930 reachable positions where the no-search move keeps the
perfect-play result), where a network trained on the same 400 small-game games alone reaches
0.899. One run proves little, so this repeats it on seeds 2 and 3 (seed 1 is exp-061's run).

HYPOTHESIS: a fixed share of 50 small-game games per 200 Connect Four games does not hold the
small game above 0.90 on any seed, and does not slow Connect Four.

PREDICTION (registered before the runs start, seeds 2 and 3, search 50, fcn head): after
1,600 Connect Four games and 400 small-game games, (a) on both seeds the small-game exact score
is below 0.90, and (b) on both seeds the Connect Four ladder score is within 0.08 below that of
the from-nothing run of the same seed at 1,600 games (scratch_s2, scratch_s3, plain Connect Four,
same seed and settings). Refuted if the small-game score reaches 0.90 on either seed, or (b)
fails on either seed. Also recorded, not part of the verdict: the new finer yardstick (win rate
against the depth-1 and depth-2 solvers, 400 games each, fixed random 3-move openings).

{DECISION_CRITERIA}"""

def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    register_once(store, experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
        changes="interleave 50 small-game games with 200 Connect Four games per round on one network; seeds 2, 3",
        conditions={"task_ref": task.ref, "benchmark_ref": task.benchmark.ref, "seed": 2, "seeds": [2, 3],
                    "config": {"head_kind": "fcn", "search_budget": 50, "rounds": 8}},
        prior_art=["exp-061-interleave-games"], tags=["swarm-games", "interleave"])

if __name__ == "__main__":
    register()
