"""exp-042: continue a policy-gradient policy with the search-trained recipe.

The recipe is exp-028's, word for word (rubric r005, imported from exp-033), with
`fast_inference` on (exact; changes no number) and nothing else different from the
openings control arm. Only the starting weights differ: a milestone from exp-040
(PolicyValueNet state dict) instead of random weights. Fresh optimizer, empty buffer.

    python experiments/exp_042_head_start.py run --start PATH.pt --seed N --root DIR [--cycles 8]
Resume: the same command.
"""
import argparse
import sys
from pathlib import Path

import torch

from _common import Store
from exp_033_flush_denormals import rubric
from harness import cycle_loop as cl
from harness.agents.policy_value import PolicyValueNet
from harness.cycle_loop import CycleLoopConfig, run_cycles
from harness.lineage import Lineage, LineageStore, RubricStore
from harness.task_repository import TaskRepository, seed_repository
from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-042-head-start"


def run(start: Path, seed: int, root: Path, cycles: int, games: int, tag: str):
    lineage_id = f"hs-{tag}-s{seed}"
    root.mkdir(parents=True, exist_ok=True)
    task = Connect4LadderTask()
    tasks = TaskRepository(root / "tasks")
    seed_repository(tasks)
    evaluation = tasks.get_evaluation("connect4")
    rubrics = RubricStore(root / "rubrics")
    r = rubrics.get(rubric().rubric_id) or rubrics.publish(rubric())
    lineages = LineageStore(root / "lineages")
    if lineages.get(lineage_id) is None:
        lineages.create(Lineage(
            lineage_id=lineage_id, task_id="connect4", rubric_id=r.rubric_id,
            description=f"{EXPERIMENT_ID}: search recipe started from {start.name}",
            task_evaluation_version=evaluation.version,
            parent_lineage="connect4-L5", restarted_from_scratch=False))
    cdir = root / "cycles" / lineage_id
    done = len(list(cdir.glob("*.json"))) if cdir.exists() else 0
    if cycles - done <= 0:
        print("nothing to do")
        return
    sd = torch.load(start, map_location="cpu")
    start_net = PolicyValueNet(6, 7, 7, 64, 128, 3)
    start_net.load_state_dict(sd["net"] if "net" in sd else sd)
    original = cl._make_trainer

    def make(rubric_, task_, seed_, cfg_):
        trainer, kind = original(rubric_, task_, seed_, cfg_)
        trainer.load_weights_from(start_net)
        return trainer, kind
    cl._make_trainer = make
    run_cycles(task, root, CycleLoopConfig(
        lineage_id=lineage_id, rubric_id=r.rubric_id, games_per_cycle=games,
        cycles=cycles - done, gate_games=200, random_eval_games=100,
        gate_rule="strict", probe_games=30, renderer="connect4_v2",
        experiment_id=EXPERIMENT_ID, seed=seed, eval_budget=0,
        eval_budget_decides=False, diverse_opponents=False, resume=True,
        fast_inference=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--start", type=Path, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--cycles", type=int, default=8)
    r.add_argument("--games", type=int, default=200)
    r.add_argument("--tag", default="pg")
    a = ap.parse_args()
    run(a.start, a.seed, a.root, a.cycles, a.games, a.tag)
