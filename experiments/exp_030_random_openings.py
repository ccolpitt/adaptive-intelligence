"""exp-030: start each self-play game with a few random moves.

The two-headed policy plays well in positions its own self-play produces and
badly in positions it never visits (hypothesis queue, item 0). The benchmark's
opponents are exhaustive searchers whose positions look nothing like
self-play. The cheapest remedy borrows no knowledge of what a good move is:
begin every training game with a few uniformly random moves, so training sees
varied positions.

Six runs, three seeds per arm, each in its OWN store directory (policy ids are
allocated by counting the lines in a store's index, so two runs sharing a
store would collide).

    register once:   python experiments/exp_030_random_openings.py register
    one run:         python experiments/exp_030_random_openings.py run \
                         --arm control|openings --seed N --root DIR
    resume:          the same `run` command; it continues from the last
                     finished cycle (whole learner state is checkpointed).
"""

import argparse
import sys
from pathlib import Path

from _common import DECISION_CRITERIA, Store, register_once

from harness.cycle_loop import CycleLoopConfig, run_cycles
from harness.lineage import Lineage, LineageStore, RubricStore, TrainingRubric
from harness.task_repository import TaskRepository, seed_repository
from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-030-random-openings"
BUDGET = 200
EVAL_BUDGET = 0
GAMES_PER_CYCLE = 200
CYCLES = 18
RANDOM_OPENING_MAX = 6
SEEDS = (101, 102, 103)
ARMS = ("control", "openings")

BASE_HYPERPARAMETERS = {
    "lr": 0.001, "weight_decay": 0.0001, "gamma": 0.99,
    "batch_size": 128, "train_steps_per_game": 4,
    "buffer_capacity": 100000, "channels": 64,
    "hidden": 128, "conv_layers": 3, "c_puct": 1.4,
    "dirichlet_noise": 0.25, "sampling_moves": 12,
    "value_loss_weight": 1.0, "mirror_augmentation": True,
}


def rubric_for(arm: str) -> TrainingRubric:
    """The control is exp-028's recipe word for word (same rubric id and
    hyperparameters). The treatment adds one setting and nothing else."""
    if arm == "control":
        hyper = dict(BASE_HYPERPARAMETERS)
        rubric_id = f"r005-two-heads-{BUDGET}"
        extra = ""
    else:
        hyper = dict(BASE_HYPERPARAMETERS, random_opening_max=RANDOM_OPENING_MAX)
        rubric_id = f"r006-two-heads-{BUDGET}-random-openings"
        extra = (f" Each game first plays a random number of moves, from 0 to "
                 f"{RANDOM_OPENING_MAX} chosen evenly, each move picked evenly "
                 f"among the legal columns. Those moves are not searched and "
                 f"are not training examples; training begins at the position "
                 f"they leave.")
    return TrainingRubric(
        rubric_id=rubric_id,
        name=f"Two heads, search of {BUDGET} positions per move"
             + ("" if arm == "control" else ", random openings"),
        description=(
            f"The policy has two outputs: a move head giving a probability per "
            f"column and a value head giving one bounded number for the "
            f"position. Before each training move the search examines up to "
            f"{BUDGET} distinct positions. The move played is sampled from the "
            f"search's attention for the first twelve searched moves, then "
            f"taken greedily. The move head is trained toward that attention "
            f"and the value head toward how the game finished. Scoring uses "
            f"the move head alone, with no search." + extra),
        learner="policy-value",
        search_budget=BUDGET,
        spend_rule="puct",
        target_kind="search-visits",
        bounded_targets=True,
        hyperparameters=hyper,
        data_rules={"self_play": True,
                    "random_opening_max": hyper.get("random_opening_max", 0)},
        notes="exp-030. Control is the exp-028 recipe unchanged.",
    )


HYPOTHESIS = f"""\
CONTEXT: The task is to win Connect 4, scored by the frozen ladder (168 games
against perfect-play opponents that search 1 to 6 moves deep, averaged, the
policy choosing in a single look with no search). The policy is a small
convolutional network (3 layers of 64 channels) with two outputs: a
probability per column and one bounded number judging the position. It learns
by playing itself, with a search of {BUDGET} positions per move, the move head
trained toward the search's attention and the value head toward the game's
result. The board is two 6x7 planes (the mover's pieces, the opponent's),
flipped to the mover's side each move. The previous best run (exp-028/029) is
tactically near-perfect on positions its own play produces and poor on
positions it never visits: in a direct investigation it took an available win
0.71 of the time and blocked 1.00 on its own positions, and the diagnostic
card reported 0.49 to 0.65 once positions from random play were included. The
ladder's opponents are exhaustive searchers whose positions resemble neither,
which is a sufficient explanation for a score near 0.70 rather than 0.90
(docs/hypothesis-queue.md, item 0).

HYPOTHESIS: if every self-play game begins with a random number of uniformly
random moves, from 0 to {RANDOM_OPENING_MAX} (not searched and not used as
training examples), instead of from the empty board, then the policy scored in
a single look will take wins and block forced losses more often on positions
from random play, and score higher on the ladder, because training will see a
much wider variety of positions, and the move head will be taught what the
search concludes in positions like the ones the benchmark presents. Only that
one setting changes (random_opening_max 0 -> {RANDOM_OPENING_MAX}); the control
is the exp-028 recipe unchanged. {RANDOM_OPENING_MAX} was chosen because six
random moves cannot end a game (a win needs seven moves), so every game still
has searched moves to learn from, and because an average of three random moves
varies the early positions a great deal while leaving most of each game to the
search. The value is a guess, not a tuned number.
Both arms run from random weights, seeds {SEEDS[0]}, {SEEDS[1]} and {SEEDS[2]},
{CYCLES} cycles of {GAMES_PER_CYCLE} games ({CYCLES * GAMES_PER_CYCLE:,} games each).

PREDICTION: at the end of {CYCLES} cycles, the mean over three seeds of the
no-search ladder score of the treatment exceeds the control's by at least 0.06
(the size of the spread between seeds seen so far), and the rate of blocking a
forced loss on positions from random play is higher by at least 0.10, with the
rate of taking an available win on those positions higher by at least 0.10.
On the policy's own positions the two arms differ by less than that. The
refuting result: the treatment's off-distribution tactical rates are not above
the control's by more than the seed spread (or are lower), which would mean the
gap between own-play and random-play positions is not caused by lack of
position variety. A ladder difference below 0.06 with three seeds is recorded
INCONCLUSIVE, not refuted. Each seed trains from random weights for a limited
budget, so absolute scores will be far below the 0.65 to 0.70 of the long
runs; only the difference between arms is the test. Unlike exp-028, the ladder
score with a 200-position search allowed is not measured each cycle (it
roughly doubles the time of a cycle and is not the score of record); every
other measurement is taken as before.

{DECISION_CRITERIA}"""


def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    store.tasks.register(task.definition())
    register_once(
        store,
        experiment_id=EXPERIMENT_ID,
        hypothesis=HYPOTHESIS,
        changes=(f"random_opening_max 0 -> {RANDOM_OPENING_MAX} (treatment arm only); "
                 f"everything else equal to exp-028; new lineages from random "
                 f"weights, one separate store per run; cycles {CYCLES}; "
                 f"games/cycle {GAMES_PER_CYCLE}; seeds {list(SEEDS)}"),
        conditions={
            "task_ref": task.ref,
            "benchmark_ref": task.benchmark.ref,
            "config": {"arms": list(ARMS), "seeds": list(SEEDS),
                       "games_per_cycle": GAMES_PER_CYCLE, "cycles": CYCLES,
                       "search_budget": BUDGET, "eval_budget": EVAL_BUDGET,
                       "random_opening_max": {"control": 0,
                                              "openings": RANDOM_OPENING_MAX},
                       "gate_rule": "strict", "renderer": "connect4_v2",
                       "self_play_only": True},
            "seed": SEEDS[0],
        },
        prior_art=["exp-028-two-heads", "exp-029-two-heads-extended"],
        tags=["lineage-5", "two-heads", "random-openings", "self-play-only",
              "swarm-openings"],
    )


def run(arm: str, seed: int, root: Path, cycles: int, scratch: bool) -> None:
    if not scratch:
        existing = Store("store").experiments.get(EXPERIMENT_ID)
        if existing is None or existing.hypothesis.strip() != HYPOTHESIS.strip():
            raise SystemExit(f"{EXPERIMENT_ID} is not registered with this exact "
                             "hypothesis; run `register` first")
    lineage_id = f"ri-{arm}-s{seed}"
    root.mkdir(parents=True, exist_ok=True)
    task = Connect4LadderTask()
    tasks = TaskRepository(root / "tasks")
    seed_repository(tasks)
    evaluation = tasks.get_evaluation("connect4")
    rubrics = RubricStore(root / "rubrics")
    rubric = rubrics.get(rubric_for(arm).rubric_id) or rubrics.publish(rubric_for(arm))
    lineages = LineageStore(root / "lineages")
    if lineages.get(lineage_id) is None:
        lineages.create(Lineage(
            lineage_id=lineage_id, task_id="connect4", rubric_id=rubric.rubric_id,
            description=f"exp-030 {arm} arm, seed {seed}. Fresh network.",
            task_evaluation_version=evaluation.version,
            parent_lineage=None, restarted_from_scratch=True))
    done_before = len(list((root / "cycles" / lineage_id).glob("*.json"))) \
        if (root / "cycles" / lineage_id).exists() else 0
    todo = cycles - done_before
    if todo <= 0:
        print(f"[{lineage_id}] already has {done_before} cycles; nothing to do")
        return
    run_cycles(task, root, CycleLoopConfig(
        lineage_id=lineage_id, rubric_id=rubric.rubric_id,
        games_per_cycle=GAMES_PER_CYCLE, cycles=todo, gate_games=200,
        random_eval_games=100, gate_rule="strict", probe_games=30,
        renderer="connect4_v2", experiment_id=EXPERIMENT_ID, seed=seed,
        eval_budget=EVAL_BUDGET, eval_budget_decides=False,
        diverse_opponents=False, resume=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=ARMS, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--cycles", type=int, default=CYCLES)
    r.add_argument("--scratch", action="store_true",
                   help="timing or testing only: skip the registration check")
    a = ap.parse_args()
    if a.cmd == "register":
        register()
    else:
        run(a.arm, a.seed, a.root, a.cycles, a.scratch)


if __name__ == "__main__":
    main()
