"""exp-034: Connect Four from random weights, the strongest sustained run.

The recipe is exp-028's (two heads, search of 200 positions per move, self-play
only, mirror images as free training data) with the speed settings that change
nothing in what is computed: fast_inference and scoring_workers=3. The score of
record (one look, no search) is taken every cycle; the slow score with a
200-position search is NOT taken (it is diagnostic and about doubles a cycle).
Fixed scoring path: two_head_search is on, so any thinking measurement is the
correct one.

    register:  python experiments/exp_034_c4_zero.py register
    run:       python experiments/exp_034_c4_zero.py run --arm main|par --root DIR
    resume:    the same command.

Arms (separate stores; the same seed, so both start from the same weights):
  main  exact speed settings only (one self-play game at a time).
  par   the same plus selfplay_workers=3 (games in groups of three, weights up
        to two games stale). That is the change measured in exp-035.
"""
import argparse
from pathlib import Path

from _common import DECISION_CRITERIA, Store, register_once

from harness.cycle_loop import CycleLoopConfig, run_cycles
from harness.lineage import Lineage, LineageStore, RubricStore, TrainingRubric
from harness.task_repository import TaskRepository, seed_repository
from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-034-c4-from-nothing-main"
BUDGET = 200
GAMES_PER_CYCLE = 200
CYCLES = 300
SEED = 301
ARMS = ("main", "par")

HYPERPARAMETERS = {
    "lr": 0.001, "weight_decay": 0.0001, "gamma": 0.99,
    "batch_size": 128, "train_steps_per_game": 4,
    "buffer_capacity": 100000, "channels": 64,
    "hidden": 128, "conv_layers": 3, "c_puct": 1.4,
    "dirichlet_noise": 0.25, "sampling_moves": 12,
    "value_loss_weight": 1.0, "mirror_augmentation": True,
}


def rubric() -> TrainingRubric:
    return TrainingRubric(
        rubric_id=f"r005-two-heads-{BUDGET}",
        name=f"Two heads, search of {BUDGET} positions per move",
        description=(
            "The policy has a move head (a probability per column) and a value "
            "head (one bounded number for the position). Before each training "
            f"move the search examines up to {BUDGET} distinct positions, the "
            "move head deciding where to look and the value head judging what "
            "it finds. The move head is trained toward where the search spent "
            "its attention, the value head toward how the game ended. Scoring "
            "uses the move head alone, with no search."),
        learner="policy-value", search_budget=BUDGET, spend_rule="puct",
        target_kind="search-visits", bounded_targets=True,
        hyperparameters=HYPERPARAMETERS,
        data_rules={"self_play": True},
        notes="Same recipe as exp-028; identical rubric id and content.")


HYPOTHESIS = f"""\
CONTEXT: The best from-nothing Connect Four policy so far (exp-028/029) scored
0.705 on the 14 standard openings of the frozen ladder (0.600 on 120 fresh
ones) after 44,000 games over many hours, reading the board once with no
search. A training cycle is now 2.6 times faster with two settings that change
no number (answers to repeated positions are remembered; the ladder is scored
in three processes), and the scoring path for thinking is fixed. Three random
openings runs (exp-030-random-openings, inconclusive) reached 0.378 after 18
cycles of 200 games with plain self-play.

HYPOTHESIS: running the exp-028 recipe unchanged from random weights, with the
two exact speed settings on and nothing else different, one seed (301), will
climb at least as fast per game as exp-028 did, and sustain it for thousands of
games because a cycle is shorter, so that the single-look ladder score passes
0.60 and 0.70 in fewer hours than the earlier run. No algorithmic change is
made in this run: it is the base line that later changes are compared to.

PREDICTION: mean ladder score (one look, no search) over cycles 56 to 60
(11,000 to 12,000 games) is at least 0.45; over cycles 146 to 150 (29,000 to
30,000 games) at least 0.55. A cycle takes at most 1,000 seconds on three cores
(logical 0, 1, 2) shared with one other training run. One seed only, so a
score within 0.09 of these numbers is inconclusive (168 ladder games).
Refuted if cycle 60 is below 0.35.

{DECISION_CRITERIA}"""


def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    store.tasks.register(task.definition())
    register_once(
        store, experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
        changes=("exp-028 recipe from random weights; fast_inference on; "
                 "scoring_workers 3; two_head_search on; eval_budget 0 (no "
                 "search scoring); cycles 300; seed 301; nothing else changed"),
        conditions={"task_ref": task.ref, "benchmark_ref": task.benchmark.ref,
                    "config": {"games_per_cycle": GAMES_PER_CYCLE, "cycles": CYCLES,
                               "search_budget": BUDGET, "eval_budget": 0,
                               "fast_inference": True, "scoring_workers": 3,
                               "two_head_search": True, "gate_rule": "strict",
                               "renderer": "connect4_v2", "self_play_only": True},
                    "seed": SEED},
        prior_art=["exp-028-two-heads", "exp-029-two-heads-extended",
                   "exp-031-faster-loop", "exp-030-random-openings"],
        tags=["lineage-5", "two-heads", "self-play-only", "swarm-c4-zero", "baseline"])


def run(arm: str, root: Path, cycles: int, scratch: bool) -> None:
    if not scratch:
        ex = Store("store").experiments.get(EXPERIMENT_ID)
        if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
            raise SystemExit(f"{EXPERIMENT_ID} not registered with this exact text")
    lineage_id = f"c4zero-{arm}"
    root.mkdir(parents=True, exist_ok=True)
    task = Connect4LadderTask()
    tasks = TaskRepository(root / "tasks"); seed_repository(tasks)
    evaluation = tasks.get_evaluation("connect4")
    rubrics = RubricStore(root / "rubrics")
    rb = rubrics.get(rubric().rubric_id) or rubrics.publish(rubric())
    lineages = LineageStore(root / "lineages")
    if lineages.get(lineage_id) is None:
        lineages.create(Lineage(
            lineage_id=lineage_id, task_id="connect4", rubric_id=rb.rubric_id,
            description=f"c4-zero {arm} arm, fresh network, seed {SEED}.",
            task_evaluation_version=evaluation.version,
            parent_lineage=None, restarted_from_scratch=True))
    d = root / "cycles" / lineage_id
    done = len(list(d.glob("*.json"))) if d.exists() else 0
    todo = cycles - done
    if todo <= 0:
        print(f"[{lineage_id}] already has {done} cycles"); return
    run_cycles(task, root, CycleLoopConfig(
        lineage_id=lineage_id, rubric_id=rb.rubric_id,
        games_per_cycle=GAMES_PER_CYCLE, cycles=todo, gate_games=200,
        random_eval_games=100, gate_rule="strict", probe_games=30,
        renderer="connect4_v2", experiment_id=EXPERIMENT_ID, seed=SEED,
        eval_budget=0, eval_budget_decides=False, diverse_opponents=False,
        resume=True, fast_inference=True, scoring_workers=3,
        two_head_search=True,
        selfplay_workers=3 if arm == "par" else 0))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=ARMS, required=True)
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--cycles", type=int, default=CYCLES)
    r.add_argument("--scratch", action="store_true")
    a = ap.parse_args()
    register() if a.cmd == "register" else run(a.arm, a.root, a.cycles, a.scratch)


if __name__ == "__main__":
    main()
