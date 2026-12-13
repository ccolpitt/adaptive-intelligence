"""Round six: standard curves and a design sweep for Connect Four self-play (games agent).
    register: python experiments/exp_066_design_sweep.py register
    run:      swarm/agents/games/queue6.sh  (one core per run, experiments/c4_curves.py)
    compare:  python experiments/compare_runs.py --runs ... """
from _common import DECISION_CRITERIA, Store, register_once
from harness.tasks.connect4_ladder import Connect4LadderTask

COMMON = """\
SETUP (all four experiments): network with 81,885 weights (head_kind conv1x1, 3 convolution layers of 64 detectors),
Adam, learning rate 0.001, weight decay 0.0001, search of 50 positions per move, 4 training steps per game, noise
0.25 in the search, random draws for the first 12 moves, 3,000 self-play games from random weights in cycles of 200
games, one core per run. Each cycle writes one row of curves (experiments/c4_curves.py). 'Level' of a run = mean
ladder score at 2,600, 2,800 and 3,000 games (the 168-game solver ladder, no search). 'Spread' = absolute difference
of that level between the two baseline runs (seeds 1 and 2), with 0.03 as a floor (one ladder score is good to about
0.05, a mean of three about 0.03). A design is AHEAD or BEHIND only if its level differs from the mean baseline level
by more than the spread; otherwise LEVEL. Arms use seed 1, so each is also compared with baseline seed 1 alone.
Speed of learning = games until the ladder first reaches 0.20 (linear interpolation between cycles)."""

EXPERIMENTS = {
    "exp-066-c4-baseline-spread": dict(
        hyp=f"""CONTEXT: round-five Connect Four runs differed by 0.05 to 0.08 on the ladder at 1,600 games between seeds.
Nothing from the design sweep can be read without knowing how far two runs of the same design differ.

{COMMON}

HYPOTHESIS: two baseline runs (seeds 1 and 2) of the same design differ by a small, measurable spread.
PREDICTION: levels of the two baselines differ by at most 0.08, and both reach ladder 0.20 between 1,000 and 2,400 games.
Refuted if the levels differ by more than 0.08. This number is the yardstick for exp-067 to exp-069.""",
        changes="two baseline runs, seeds 1 and 2"),
    "exp-067-c4-random-draw-length": dict(
        hyp=f"""CONTEXT: self-play draws the move at random in proportion to the search's visit counts for the first 12
moves (sampling_moves = 12), then plays the most-visited move. The 12 was copied from the literature and never tested here.
The owner asked to try drawing at random all the way through.

{COMMON}

HYPOTHESIS: drawing at random for the whole game (sampling_moves 42) makes self-play see more distinct positions but,
because a search of 50 positions gives noisy visit counts, it also trains the move output on weaker late-game play, so it
does not learn faster per game.
ARMS: sampling_moves 42; sampling_moves 4; baseline 12.
PREDICTION: at 3,000 games the number of distinct positions seen is at least 5% higher with 42 than with 12 and lower with 4
than with 12; the level with 42 is not AHEAD of the baseline (it is LEVEL or BEHIND); the level with 4 is LEVEL or BEHIND.
Refuted if the level with 42 is AHEAD of baseline.""",
        changes="sampling_moves 42 and 4 against 12"),
    "exp-068-c4-depth-width": dict(
        hyp=f"""CONTEXT: the champion's body has 64 detectors per layer in 3 layers; 17 of its 64 first-layer detectors never fire.
The owner asked whether number of convolution layers matters.

{COMMON}

HYPOTHESIS: width matters more than depth at this size: 16 detectors per layer (11,325 weights) learns slower than 64, while
32 per layer (25,629 weights), 2 layers (44,829) and 5 layers (155,997) are level with the baseline per game played.
ARMS: 2 layers; 5 layers; 32 detectors; 16 detectors; baseline 3 layers of 64.
PREDICTION: 16 detectors is BEHIND the baseline; 32 detectors, 2 layers and 5 layers are LEVEL.
Refuted if 16 detectors is not BEHIND, or if both 32 detectors and 2 layers are BEHIND or AHEAD (width and depth matter
together). Partly supported if only some of the LEVEL predictions fail.""",
        changes="2 and 5 convolution layers, 32 and 16 detectors per layer"),
    "exp-069-c4-learning-rate": dict(
        hyp=f"""CONTEXT: every Connect Four run so far used learning rate 0.001. The owner asked whether the learning rate matters.

{COMMON}

HYPOTHESIS: with only 12,000 training steps in 3,000 games, a lower rate (0.0003) learns slower per game, and a higher rate
(0.003) is level or faster early but not better at 3,000 games.
ARMS: 0.0003; 0.003; baseline 0.001.
PREDICTION: 0.0003 is BEHIND the baseline in level; 0.003 is LEVEL or AHEAD in games to ladder 0.20 and not AHEAD in level.
Refuted if 0.0003 is LEVEL or AHEAD in level.""",
        changes="learning rate 0.0003 and 0.003 against 0.001"),
}


def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    for eid, e in EXPERIMENTS.items():
        register_once(store, experiment_id=eid, hypothesis=e["hyp"] + "\n\n" + DECISION_CRITERIA,
                      changes=e["changes"],
                      conditions={"task_ref": task.ref, "benchmark_ref": task.benchmark.ref,
                                  "seed": 1, "config": {"head_kind": "conv1x1", "search_budget": 50, "games": 3000}},
                      prior_art=["exp-063-mixed-lessons-games"], tags=["swarm-games", "round6", "design-sweep"])


if __name__ == "__main__":
    register()
