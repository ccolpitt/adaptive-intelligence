"""Round seven: four runs per design for the random-draw length, and a quieter yardstick (games agent).
    register: python experiments/exp_080_draw_length_four_runs.py register
    run:      swarm/agents/games/queue7.sh   (one core per run, experiments/c4_curves.py)
    analyse:  swarm/agents/games/analyze7.py """
from _common import DECISION_CRITERIA, Store, register_once
from harness.tasks.connect4_ladder import Connect4LadderTask

COMMON = """\
SETUP: network with 81,885 weights, Adam, learning rate 0.001, search of 50 positions per move, 3,000 self-play games
from random weights, cycles of 200 games, one core per run. 'Draw for N moves' = the move is drawn at random in proportion to
the search's visit counts for the first N moves of a game, then the most-visited move is played (N = 4, 12, 42; 12 is the
baseline of round six, 42 is the whole game). Four runs per design (seeds 1 to 4; seed 1 of 4 and 42 and all four of 12
exist from round six). 'Level' = mean ladder score (168-game solver ladder, no search) at 2,600, 2,800 and 3,000 games.
A design is OUTSIDE if its median level is above the largest level of every other design's four runs, or its range does
not overlap any other design's range; otherwise INSIDE the spread."""

EXPERIMENTS = {
    "exp-080-c4-yardstick-noise": dict(
        hyp=f"""CONTEXT: four baseline runs differed by 0.142 in level; no design could be ranked.
{COMMON}
HYPOTHESIS: some measure that costs no training (agreement with the solver's move on fixed solved positions, share of
decisive positions kept, win rate against the one-ahead solver) shows less between-run spread, relative to the gain from
1,000 to 3,000 games, than the ladder score does.
PREDICTION: for the four baseline runs, (largest minus smallest value at 3,000 games) divided by (mean gain 1,000 to 3,000
games) is below 0.8 for the ladder-free measure with the smallest ratio, and above 1.0 for the ladder score.
Refuted if no new measure has a smaller ratio than the ladder score.""",
        changes="analysis only, on the four baseline runs"),
    "exp-081-c4-draw-length-four-runs": dict(
        hyp=f"""CONTEXT: in round six a single run with the draw for 4 moves scored 0.250, against 0.131 mean for four baselines
(range 0.077 to 0.219); the draw for 42 moves scored 0.109.
{COMMON}
HYPOTHESIS: a draw for only the first 4 moves learns faster than 12 or 42.
PREDICTION: the median level of the four 4-move runs exceeds the median of the 12-move runs by at least 0.05, and the 4-move
range is not entirely inside the 12-move range. The 42-move median is not above the 12-move median.
Refuted if the 4-move median is not above the 12-move median, or if two or more 4-move runs are below the 12-move median.""",
        changes="six new runs: draw for 4 and 42 moves, seeds 2 to 4"),
}


def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    for eid, e in EXPERIMENTS.items():
        register_once(store, experiment_id=eid, hypothesis=e["hyp"] + "\n\n" + DECISION_CRITERIA,
                      changes=e["changes"],
                      conditions={"task_ref": task.ref, "benchmark_ref": task.benchmark.ref,
                                  "seed": 1, "config": {"head_kind": "conv1x1", "search_budget": 50, "games": 3000}},
                      prior_art=["exp-067-c4-random-draw-length"], tags=["swarm-games", "round7"])


if __name__ == "__main__":
    register()
