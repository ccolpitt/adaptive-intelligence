"""g000: does "add a node when learning stalls" master tasks that plain
gradient descent cannot?

This is the first experiment of the growing-networks stream and the template
for the ones that follow: it writes itself down before it runs, runs every
arm on every seed, and lets the verdict calculator judge the prediction.

Run (from the repository root):
    python growing_networks/experiments/g000_grow_when_stuck.py            # register, run, report
    python growing_networks/experiments/g000_grow_when_stuck.py --dry      # run and print only

The question in plain words. A network with no hidden node can learn "and"
and "or" but not "same" (are the two inputs equal?). Plain gradient descent
can only change strengths, so it can never fix that. The simplest growth rule
is: if the error has stopped falling and the task is not mastered, add one
hidden node. Does that rule get there, and how much network does it use?
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from growing_networks.core import evaluator, representations, tasks  # noqa: E402
from growing_networks.core.network import (Network, add_connected_node,  # noqa: E402
                                           connect_inputs_to_outputs)
from swarm import protocol  # noqa: E402

EXPERIMENT_ID = "g000-grow-when-stuck"
TASKS = [tasks.AND, tasks.OR, tasks.SAME, tasks.DIFFERENT, tasks.AND_THEN_OR, tasks.OR_THEN_AND]
REP = representations.SIGNED
SEEDS = list(range(10))
MAX_STEPS = 5000        # one step shows the network every question once
RATE = 0.5              # how far each gradient step moves
WINDOW = 200            # steps over which the error must fall...
MIN_DROP = 0.01         # ...by at least this share, or learning counts as stalled
MAX_HIDDEN = 6


def run_one(task, arm, seed):
    rng = np.random.default_rng(seed)
    net = Network(task.n_inputs, task.n_outputs, output_squash=REP.output_squash)
    connect_inputs_to_outputs(net, rng)
    x, y = REP.inputs(task), REP.targets(task)
    errors = []
    last_growth = 0
    steps_to_mastery = None
    for step in range(1, MAX_STEPS + 1):
        net.step = step
        errors.append(net.gradient_step(x, y, RATE))
        if evaluator.score(net, task, REP)["mastered"]:
            steps_to_mastery = step
            break
        stalled = (step - last_growth >= WINDOW
                   and errors[-1] > (1 - MIN_DROP) * errors[-WINDOW])
        if arm == "grow" and stalled and net.n_hidden < MAX_HIDDEN:
            add_connected_node(net, rng)
            last_growth = step
    return {"steps_to_mastery": steps_to_mastery, "mastered": int(steps_to_mastery is not None),
            "hidden": net.n_hidden, "connections": net.n_connections}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="run and print, record nothing")
    args = ap.parse_args()

    prediction = {"all": [
        # plain gradient descent never masters "same" or "different"...
        {"measure": "mastered:same", "arm": "plain", "is": "<=", "value": 0, "stat": "max"},
        {"measure": "mastered:different", "arm": "plain", "is": "<=", "value": 0, "stat": "max"},
        # ...the growth rule masters both inside the budget on the median seed...
        {"measure": "steps_to_mastery:same", "arm": "grow", "is": "<", "value": MAX_STEPS},
        {"measure": "steps_to_mastery:different", "arm": "grow", "is": "<", "value": MAX_STEPS},
        # ...and it adds nothing where nothing is needed.
        {"measure": "hidden:and", "arm": "grow", "is": "<=", "value": 0, "stat": "max"},
        {"measure": "hidden:or", "arm": "grow", "is": "<=", "value": 0, "stat": "max"},
    ]}
    if not args.dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="coordinator",
            question="Does adding a node when learning stalls master tasks that plain "
                     "gradient descent cannot, without adding nodes where none are needed?",
            hypothesis="A network with no hidden node cannot do 'same' or 'different'. "
                       "Gradient descent only changes strengths, so it stays stuck. A rule "
                       "that adds one hidden node whenever the error stops falling will get "
                       "unstuck, and will add nothing on 'and' and 'or'.",
            prediction=prediction,
            arms={"plain": "gradient steps only",
                  "grow": f"gradient steps; add one connected hidden node when the error has "
                          f"not fallen {MIN_DROP:.0%} in {WINDOW} steps and the task is not mastered"},
            tasks=[t.key for t in TASKS], representation=REP.key, seeds=SEEDS,
            budget={"steps": MAX_STEPS, "max_hidden": MAX_HIDDEN, "rate": RATE},
            command="python growing_networks/experiments/g000_grow_when_stuck.py",
            script="growing_networks/experiments/g000_grow_when_stuck.py",
            components=protocol.component_versions(
                ["network", "task ladder", "representation", "evaluator",
                 "experiment protocol", "verdict calculator"]),
            source="Fahlman and Lebiere 1990 (cascade correlation) for the idea of adding a "
                   "node when error stalls; this is a much simpler rule.",
        ))

    results = {"arms": {"plain": {}, "grow": {}}}
    for arm in ("plain", "grow"):
        for task in TASKS:
            runs = [run_one(task, arm, seed) for seed in SEEDS]
            for measure in ("steps_to_mastery", "mastered", "hidden", "connections"):
                results["arms"][arm][f"{measure}:{task.name}"] = [r[measure] for r in runs]

    print(f"{'task':<14}{'arm':<7}{'mastered':<10}{'median steps':<14}{'hidden (max)':<14}connections (max)")
    for task in TASKS:
        for arm in ("plain", "grow"):
            r = results["arms"][arm]
            steps = sorted(float("inf") if s is None else s for s in r[f"steps_to_mastery:{task.name}"])
            med = steps[len(steps) // 2]
            print(f"{task.name:<14}{arm:<7}{sum(r[f'mastered:{task.name}'])}/{len(SEEDS):<8}"
                  f"{'never' if med == float('inf') else int(med):<14}"
                  f"{max(r[f'hidden:{task.name}']):<14}{max(r[f'connections:{task.name}'])}")

    judged = protocol.judge(prediction, results)
    print("\nverdict:", judged["verdict"])
    if not args.dry:
        protocol.report(EXPERIMENT_ID, results,
                        notes="First run of the template experiment.")
        protocol.post("coordinator", "finding",
                      f"{EXPERIMENT_ID}: verdict {judged['verdict']}. See "
                      f"growing_networks/records/experiments.jsonl.", stream="growing networks",
                      refs=[EXPERIMENT_ID])


if __name__ == "__main__":
    main()
