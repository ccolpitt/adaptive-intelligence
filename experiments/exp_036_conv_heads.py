"""exp-036: move and value heads that keep the board's shape (1x1 convolutions).

Control: the `par` arm of exp-035 (same seed 301, same recipe, same speed
settings including selfplay_workers=3, dense heads). Treatment: the same with
head_kind="conv1x1". New lineage from random weights, because the network's
shape changes.

    register:  python experiments/exp_036_conv_heads.py register
    run:       python experiments/exp_036_conv_heads.py run --root DIR
"""
import argparse
from pathlib import Path

from _common import DECISION_CRITERIA, Store, register_once

import exp_034_c4_zero as base
from harness.cycle_loop import CycleLoopConfig, run_cycles
from harness.lineage import Lineage, LineageStore, RubricStore, TrainingRubric
from harness.task_repository import TaskRepository, seed_repository
from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-036-conv-heads"
RUBRIC_ID = "r006-two-heads-conv1x1-200"

HYPOTHESIS = f"""\
CONTEXT: Two separate diagnoses (docs/hypothesis-queue.md, item 0g) pointed at
the same part of the network. The trunk's output (64 channels on the 6x7 board,
2,688 numbers) is flattened straight into a 128-unit dense layer, so which
column a diagonal line lands on has to be rebuilt inside that layer. The
champion's take-the-win rate is poor off its own positions with no geometric
pattern, and its block rate on diagonals is much lower than on vertical lines.
AlphaZero squeezes the channels at every cell with a 1x1 convolution, so the
board keeps its shape until a small final layer.

HYPOTHESIS: if each head first squeezes the trunk's channels with a 1x1
convolution (policy: 2 channels, value: 1 channel) and only then flattens
(84 and 42 numbers), the policy reading the board once will learn faster per
game, because a move's score can be computed from the cells around it instead
of from a dense mixing of every cell. Only that changes: the trunk, search,
recipe, seed (301) and speed settings equal the `par` arm of
exp-035-parallel-selfplay. The head variant has about 6,500 head weights
instead of about 690,000.

PREDICTION: at equal numbers of games (compare cycles 18 to 22, i.e. around
4,000 games), the mean single-look ladder score of the 1x1 arm exceeds the
dense arm's by at least 0.09 (the smallest gap one seed per arm can show with
168 ladder games). Take-the-win rate on positions from random play is also at
least 0.10 higher on the final policy. A smaller or negative difference is
inconclusive for 0 to 0.09 and refuted if the 1x1 arm is lower by more than
0.09. Cycle time is not expected to rise (the head is smaller). One seed per
arm: a result is a lead for a three-seed run, not a ranking.

{DECISION_CRITERIA}"""


def rubric() -> TrainingRubric:
    h = dict(base.HYPERPARAMETERS, head_kind="conv1x1")
    return TrainingRubric(
        rubric_id=RUBRIC_ID, name="Two heads with 1x1 convolution heads, search of 200",
        description=(
            "As r005-two-heads-200, except each head begins with a 1x1 "
            "convolution that squeezes the trunk's channels at every cell "
            "(policy to 2 channels, value to 1), keeping the board's shape, "
            "and flattens only afterwards."),
        learner="policy-value", search_budget=base.BUDGET, spend_rule="puct",
        target_kind="search-visits", bounded_targets=True,
        hyperparameters=h, data_rules={"self_play": True},
        notes="Item 0g of docs/hypothesis-queue.md.")


def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    store.tasks.register(task.definition())
    register_once(
        store, experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
        changes="head_kind dense -> conv1x1 (new lineage from random weights); "
                "all else equal to exp-035 par arm (seed 301, selfplay_workers 3)",
        conditions={"task_ref": task.ref, "benchmark_ref": task.benchmark.ref,
                    "config": {"games_per_cycle": 200, "selfplay_workers": 3,
                               "fast_inference": True, "scoring_workers": 3,
                               "head_kind": "conv1x1", "control": "exp-035 par arm",
                               "renderer": "connect4_v2", "self_play_only": True},
                    "seed": 301},
        prior_art=["exp-035-parallel-selfplay", "exp-034-c4-from-nothing-main"],
        tags=["lineage-5", "swarm-c4-zero", "conv-heads", "item-0g"])


def run(root: Path, cycles: int) -> None:
    ex = Store("store").experiments.get(EXPERIMENT_ID)
    if ex is None or ex.hypothesis.strip() != HYPOTHESIS.strip():
        raise SystemExit(f"{EXPERIMENT_ID} not registered with this exact text")
    lineage_id = "c4zero-head"
    root.mkdir(parents=True, exist_ok=True)
    task = Connect4LadderTask()
    tasks = TaskRepository(root / "tasks"); seed_repository(tasks)
    evaluation = tasks.get_evaluation("connect4")
    rubrics = RubricStore(root / "rubrics")
    rb = rubrics.get(RUBRIC_ID) or rubrics.publish(rubric())
    lineages = LineageStore(root / "lineages")
    if lineages.get(lineage_id) is None:
        lineages.create(Lineage(
            lineage_id=lineage_id, task_id="connect4", rubric_id=rb.rubric_id,
            description="c4-zero 1x1-convolution heads, fresh network, seed 301.",
            task_evaluation_version=evaluation.version,
            parent_lineage=None, restarted_from_scratch=True))
    d = root / "cycles" / lineage_id
    done = len(list(d.glob("*.json"))) if d.exists() else 0
    todo = cycles - done
    if todo <= 0:
        print(f"[{lineage_id}] already has {done} cycles"); return
    run_cycles(task, root, CycleLoopConfig(
        lineage_id=lineage_id, rubric_id=rb.rubric_id, games_per_cycle=200,
        cycles=todo, gate_games=200, random_eval_games=100, gate_rule="strict",
        probe_games=30, renderer="connect4_v2", experiment_id=EXPERIMENT_ID,
        seed=base.SEED, eval_budget=0, eval_budget_decides=False,
        diverse_opponents=False, resume=True, fast_inference=True,
        scoring_workers=3, two_head_search=True, selfplay_workers=3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run")
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--cycles", type=int, default=300)
    a = ap.parse_args()
    register() if a.cmd == "register" else run(a.root, a.cycles)
