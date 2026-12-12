"""exp-033: is treating tiny weights as zero safe for learning?

Ready to launch, NOT launched. Written by `connect-four` in round two.

The question. A trained Connect Four network has about 7% of its weights so
small (below 1.2e-38, "denormal" numbers) that the processor handles them
slowly: one training step takes 896 ms with them and 82 ms with them treated
as zero, and the whole self-play cycle is 1.3x faster at the self-play step
alone (faster-loop, exp-031). Network outputs are identical on 3,000
positions, but training is not bit-identical afterwards. Tiny weights only
exist after long training, so a run from random weights cannot test this;
every run here starts from the trained champion's weights instead.

Two arms, three seeds each, one run per core, each in its own store:
    control   flush_denormals off
    flush     flush_denormals on
Both arms use fast_inference (exact, changes no number) so that the only
difference between arms is the flush setting.

    register once:  python experiments/exp_033_flush_denormals.py register
    one run:        python experiments/exp_033_flush_denormals.py run \
                        --arm control|flush --seed N --root DIR
    resume:         the same `run` command (continues from the last finished cycle)
    read the runs:  python experiments/exp_033_flush_denormals.py analyze --roots DIR [DIR ...]

Use one thread per process (OMP_NUM_THREADS=1 etc.) and `taskset -c <core>`.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from _common import DECISION_CRITERIA, Store, register_once

from harness import cycle_loop as cl
from harness.cycle_loop import CycleLoopConfig, run_cycles
from harness.lineage import Lineage, LineageStore, RubricStore, TrainingRubric
from harness.task_repository import TaskRepository, seed_repository
from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-033-flush-denormals"
START_POLICY = "connect4-L5-pol-00190"
BUDGET = 200
GAMES_PER_CYCLE = 200
CYCLES = 12
SEEDS = (201, 202, 203)
ARMS = ("control", "flush")
LAST_CYCLES = 5            # the measure is the mean of the last five cycles
MARGIN = 0.04              # "no worse": flush arm at least control minus this

HYPERPARAMETERS = {
    "lr": 0.001, "weight_decay": 0.0001, "gamma": 0.99,
    "batch_size": 128, "train_steps_per_game": 4,
    "buffer_capacity": 100000, "channels": 64,
    "hidden": 128, "conv_layers": 3, "c_puct": 1.4,
    "dirichlet_noise": 0.25, "sampling_moves": 12,
    "value_loss_weight": 1.0, "mirror_augmentation": True,
}


def rubric() -> TrainingRubric:
    """The exp-028 recipe word for word (same id and settings as exp-029)."""
    return TrainingRubric(
        rubric_id=f"r005-two-heads-{BUDGET}",
        name=f"Two heads, search of {BUDGET} positions per move",
        description=(
            f"The policy has two outputs: a move head giving a probability per "
            f"column and a value head giving one bounded number for the "
            f"position. Before each training move the search examines up to "
            f"{BUDGET} distinct positions. The move played is sampled from the "
            f"search's attention for the first twelve searched moves, then "
            f"taken greedily. The move head is trained toward that attention "
            f"and the value head toward how the game finished. Scoring uses "
            f"the move head alone, with no search."),
        learner="policy-value", search_budget=BUDGET, spend_rule="puct",
        target_kind="search-visits", bounded_targets=True,
        hyperparameters=dict(HYPERPARAMETERS),
        data_rules={"self_play": True},
        notes="Same recipe as exp-028/029.",
    )


HYPOTHESIS = f"""\
CONTEXT: The two-headed Connect Four policy (exp-028/029) was trained for
220 cycles; its champion {START_POLICY} scores 0.705 on the frozen ladder
(168 games, no search; the best of 220 tries, about 0.66 on openings it was not
chosen on). Weight decay has left 54,212 of its 765,256 weights (7%) below
1.2e-38, where x86 processors compute many times slower: a training step takes
896 ms with them and 82 ms with the processor told to treat such numbers as
zero (flush_denormals, harness/parallel.py), and self-play per game is 3.4x
faster with it on (faster-loop, exp-031, one measurement on a loaded machine).
Outputs of the network were identical on 3,000 positions with and without it,
but weights after 8 training games differ by up to 0.028, so training is not
bit-identical. Nobody has measured whether learning is the same. A run from
random weights has no tiny weights, so it cannot answer; this experiment starts
both arms from {START_POLICY}'s weights, with a fresh optimizer and an empty
buffer (the same cold restart exp-029 made at cycle 60, which cost 0.23 of
score and 27 cycles to recover, so the first cycles of both arms are a
recovery and the comparison is of the two curves).

HYPOTHESIS: treating numbers below 1.2e-38 as zero does not change what is
learned, only how fast it is computed, because those weights contribute
nothing measurable to any output and the changes that matter are many orders
of magnitude larger.

PREDICTION, written before the runs: with {len(SEEDS)} seeds per arm,
{CYCLES} cycles of {GAMES_PER_CYCLE} games from {START_POLICY}'s weights, the
mean over seeds of each run's mean no-search ladder score over its last
{LAST_CYCLES} cycles is, for the flush arm, no lower than the control arm's
minus {MARGIN} (so a drop larger than {MARGIN} refutes safety), AND the flush
arm's seconds per cycle (from the cycle records) are at most 0.75 of the
control arm's on the same kind of core. The ladder score of 168 games has a
noise floor of 0.09 for one reading; averaging {LAST_CYCLES} cycles and
{len(SEEDS)} seeds gives a spread of roughly 0.02 to 0.03 (challengers' cycle
scores had a standard deviation of 0.034 in exp-029), so the test can see a
drop of 0.04 or more and cannot see a drop smaller than that. A flush-arm
mean more than {MARGIN} below the control's refutes it; within {MARGIN} it is
SUPPORTED as 'not worse by more than {MARGIN}', not as 'identical'. Second
reading, reported with the first and not part of the prediction: both arms'
final challenger scored on evaluation version 2's fresh openings, once it
exists, and the fraction of weights below 1.2e-38 at the end of each run (the cycle
records' weight-distribution probe).
{DECISION_CRITERIA}"""


def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    store.tasks.register(task.definition())
    register_once(
        store,
        experiment_id=EXPERIMENT_ID,
        hypothesis=HYPOTHESIS,
        changes=(f"flush_denormals False -> True (flush arm only); both arms use "
                 f"fast_inference; start from {START_POLICY} weights, new lineage "
                 f"and separate store per run; {CYCLES} cycles of "
                 f"{GAMES_PER_CYCLE} games; seeds {list(SEEDS)}"),
        conditions={
            "task_ref": task.ref,
            "benchmark_ref": task.benchmark.ref,
            "config": {"arms": list(ARMS), "seeds": list(SEEDS),
                       "games_per_cycle": GAMES_PER_CYCLE, "cycles": CYCLES,
                       "search_budget": BUDGET, "eval_budget": 0,
                       "start_weights": START_POLICY, "fast_inference": True,
                       "gate_rule": "strict", "renderer": "connect4_v2",
                       "self_play_only": True, "measure_last_cycles": LAST_CYCLES,
                       "margin": MARGIN},
            "seed": SEEDS[0],
        },
        prior_art=["exp-031-faster-loop", "exp-029-two-heads-extended"],
        input_policies=[START_POLICY],
        tags=["lineage-5", "speed", "flush-denormals", "swarm-connect-four"],
    )
    print(f"registered {EXPERIMENT_ID}")


def run(arm: str, seed: int, root: Path, cycles: int, scratch: bool,
        games: int, source_store: Path) -> None:
    if not scratch:
        existing = Store("store").experiments.get(EXPERIMENT_ID)
        if existing is None or existing.hypothesis.strip() != HYPOTHESIS.strip():
            raise SystemExit(f"{EXPERIMENT_ID} is not registered with this exact "
                             "hypothesis; run `register` first")
    lineage_id = f"fd-{arm}-s{seed}"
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
            description=f"{EXPERIMENT_ID} {arm} arm, seed {seed}. Starts from "
                        f"{START_POLICY}'s weights.",
            task_evaluation_version=evaluation.version,
            parent_lineage="connect4-L5", restarted_from_scratch=False))
    cdir = root / "cycles" / lineage_id
    done_before = len(list(cdir.glob("*.json"))) if cdir.exists() else 0
    todo = cycles - done_before
    if todo <= 0:
        print(f"[{lineage_id}] already has {done_before} cycles; nothing to do")
        return

    # Start from the trained weights. Only when there is no checkpoint yet:
    # a resumed run reloads its own learner state afterwards (cycle_loop).
    original_make = cl._make_trainer
    start_module = torch.jit.load(str(source_store / "archive" / f"{START_POLICY}.pt"))

    def make(rubric_, task_, seed_, cfg_):
        trainer, kind = original_make(rubric_, task_, seed_, cfg_)
        trainer.load_weights_from(start_module)
        return trainer, kind
    cl._make_trainer = make

    run_cycles(task, root, CycleLoopConfig(
        lineage_id=lineage_id, rubric_id=r.rubric_id,
        games_per_cycle=games, cycles=todo, gate_games=200,
        random_eval_games=100, gate_rule="strict", probe_games=30,
        renderer="connect4_v2", experiment_id=EXPERIMENT_ID, seed=seed,
        eval_budget=0, eval_budget_decides=False,
        diverse_opponents=False, resume=True,
        fast_inference=True, flush_denormals=(arm == "flush")))


def analyze(roots) -> None:
    """Per run: ladder score by cycle. Per arm: the measure of the prediction.
    Cycle records are JSON files under <root>/cycles/<lineage>/."""
    runs = {}
    for root in roots:
        for cdir in sorted((Path(root) / "cycles").glob("fd-*")):
            arm = cdir.name.split("-")[1]
            records = [json.loads(p.read_text()) for p in sorted(cdir.glob("*.json"))]
            runs[cdir.name] = (arm, records)
    if not runs:
        raise SystemExit("no cycle records found")

    def score(rec):
        ev = rec.get("evaluation", rec)
        return ev.get("score")

    def seconds(rec):
        return rec.get("wall_seconds")

    arms = {}
    for name, (arm, recs) in sorted(runs.items()):
        scores = [score(r) for r in recs]
        secs = [seconds(r) for r in recs]
        print(f"{name:18s} cycles {len(recs):2d}  scores "
              + " ".join(f"{s:.3f}" for s in scores if s is not None))
        if len(recs) >= LAST_CYCLES:
            last = [s for s in scores[-LAST_CYCLES:] if s is not None]
            arms.setdefault(arm, {"last": [], "secs": []})
            arms[arm]["last"].append(float(np.mean(last)))
            arms[arm]["secs"].append(float(np.mean([s for s in secs if s])) if any(secs) else None)
    for arm, d in arms.items():
        print(f"{arm:8s} mean of last {LAST_CYCLES}: {np.mean(d['last']):.4f} "
              f"over {len(d['last'])} seeds {['%.3f' % x for x in d['last']]}  "
              f"seconds/cycle {d['secs']}")
    if set(arms) == set(ARMS):
        diff = np.mean(arms["flush"]["last"]) - np.mean(arms["control"]["last"])
        print(f"flush minus control: {diff:+.4f}  (refuted if below {-MARGIN})")
        c, f = arms["control"]["secs"], arms["flush"]["secs"]
        if all(x is not None for x in c + f):
            print(f"seconds per cycle, flush / control: {np.mean(f) / np.mean(c):.2f}  (predicted at most 0.75)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=ARMS, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--cycles", type=int, default=CYCLES)
    r.add_argument("--games", type=int, default=GAMES_PER_CYCLE)
    r.add_argument("--source-store", type=Path, default=Store("store").root,
                   help="where the start policy's weights are (default: this repository's store)")
    r.add_argument("--scratch", action="store_true",
                   help="plumbing test only: skip the registration check")
    a = sub.add_parser("analyze")
    a.add_argument("--roots", type=Path, nargs="+", required=True)
    args = ap.parse_args()
    if args.cmd == "register":
        register()
    elif args.cmd == "analyze":
        analyze(args.roots)
    else:
        run(args.arm, args.seed, args.root, args.cycles, args.scratch, args.games,
            args.source_store)


if __name__ == "__main__":
    main()
