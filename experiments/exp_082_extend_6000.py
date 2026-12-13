"""Round seven: extend four baseline runs and two 4-move runs from 3,000 to 6,000 games (games agent).
    register: python experiments/exp_082_extend_6000.py register    run: swarm/agents/games/queue7b.sh"""
from _common import DECISION_CRITERIA, Store, register_once
from harness.tasks.connect4_ladder import Connect4LadderTask

HYP = """CONTEXT: round six found the spread between same-design runs opens only after about 2,000 games. Extra processor time
after the 3,000-game runs is used to continue four baseline runs (draw for 12 moves, seeds 1 to 4) and two runs with the draw
for 4 moves (seeds 1 and 2) to 6,000 games, resuming from their saved state. Same setup as exp-081 (81,885 weights,
search 50, learning rate 0.001, cycles of 200 games). A hard stop at 17:55 UTC may cut some runs short; they are compared at
the largest game count all runs of the comparison reached.
HYPOTHESIS: the range between baseline runs grows after 3,000 games, and the 4-move runs stay above the baseline median.
PREDICTION: the range of the four baseline ladder scores (mean of the last three cycles) at the common largest game count
above 3,000 is larger than at 3,000 games (0.142); both 4-move runs are above the baseline median.
Refuted if the baseline range is smaller than 0.142, or if either 4-move run is below the baseline median."""


def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    register_once(store, experiment_id="exp-082-c4-extend-6000", hypothesis=HYP + "\n\n" + DECISION_CRITERIA,
                  changes="continue six runs from 3,000 to 6,000 games",
                  conditions={"task_ref": task.ref, "benchmark_ref": task.benchmark.ref,
                              "seed": 1, "config": {"head_kind": "conv1x1", "search_budget": 50, "games": 6000}},
                  prior_art=["exp-081-c4-draw-length-four-runs"], tags=["swarm-games", "round7"])


if __name__ == "__main__":
    register()
