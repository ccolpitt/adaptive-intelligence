"""t001: does the way yes/no values are shown to a network change what it
costs to learn them, and the size of network needed?

Representations (arms): signed (+1/-1; the control, it is the project
default), zero_one (1/0, output read at 0.5), dual_rail (two input nodes per
variable: one on when true, one on when false). zero_one is run at the same
step size as the control AND at a step size tuned on separate seeds, because
its output squashing function has a four times smaller slope and so a
different step size is not the same experiment.

Pilot (seeds 100-104, not in the registered seed list) chose the step size
and the 5000-step budget; see swarm/agents/tasks/notes.md.

Run: python growing_networks/work/tasks/t001_booleans_three_ways.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import *  # noqa: E402,F401,F403
from swarm import protocol  # noqa: E402

EXPERIMENT_ID = "t001-booleans-three-ways"
PARITY3 = tasks.boolean_function(3, 105)  # name bool3_105: 3-input parity
TASKS = [tasks.AND, tasks.OR, tasks.SAME, tasks.DIFFERENT, tasks.AND_THEN_OR,
         tasks.OR_THEN_AND, PARITY3]
NAMES = {t.name: t for t in TASKS}
SEEDS = list(range(10))
HIDDEN = [0, 1, 2, 3]
MAX_STEPS = 5000
INIT = 0.5
ARMS = {  # arm -> (representation, step size)
    "signed": (SIGNED, 1.0),
    "zero_one": (ZERO_ONE, 1.0),
    "zero_one_tuned": (ZERO_ONE, 12.0),
    "dual_rail": (DUAL_RAIL, 1.0),
}


def run(task, rep, rate, h, seed):
    rng = np.random.default_rng(seed)
    net = make_net(task.n_inputs * width_of(rep), h, rng, INIT, rep.output_squash)
    steps = train(net, task, rep, rate, MAX_STEPS)
    return steps, net.n_connections


def main():
    prediction = {"all": [
        # harness check against the proof: no hidden node, no mastery of same/different/parity3
        *[{"measure": f"mastered:{t}:h0", "arm": a, "is": "<=", "value": 0, "stat": "max"}
          for a in ARMS for t in ("same", "different", "bool3_105")],
        # the size needed does not depend on the representation (yardstick: and/or 0, same 1)
        *[{"measure": "min_hidden:same", "arm": a, "is": "<=", "value": 1} for a in ARMS],
        *[{"measure": "min_hidden:and", "arm": a, "is": "<=", "value": 0} for a in ARMS],
        # the cost in examples does: 1/0 at the same step size is much slower than +1/-1
        {"measure": "steps:same:h1", "arm": "zero_one", "is": ">", "than_arm": "signed", "times": 3.0},
        # ...but most of that is step size: tuned, zero_one is within 2x of signed
        {"measure": "steps:same:h1", "arm": "zero_one_tuned", "is": "<=", "than_arm": "signed", "times": 2.0},
        # dual rail is within 2x of signed
        {"measure": "steps:same:h1", "arm": "dual_rail", "is": "<=", "than_arm": "signed", "times": 2.0},
    ]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="Does showing yes/no values as +1/-1, 1/0 or one input line per value change "
                     "how many steps a network needs and how many hidden nodes it needs?",
            hypothesis="The smallest workable network is a property of the task (yardstick), so the "
                       "minimum number of hidden nodes a network finds will not depend on the "
                       "representation. The number of steps will: 1/0 with the same step size is far "
                       "slower than +1/-1 (its output squashing has a quarter of the slope), but a "
                       "step size tuned for it removes most of the gap.",
            prediction=prediction,
            arms={"signed": "+1/-1, output tanh read by sign, step size 1.0 (control)",
                  "zero_one": "1/0, output sigmoid read at 0.5, step size 1.0",
                  "zero_one_tuned": "1/0 as above, step size 12.0 (best of 0.5..25 on pilot seeds 100-104)",
                  "dual_rail": "two input nodes per variable (true-line, false-line), +1/-1 output, step size 1.0"},
            tasks=[t.key for t in TASKS], representation="signed, zero_one, dual_rail",
            seeds=SEEDS,
            budget={"max_steps": MAX_STEPS, "hidden_nodes_tried": HIDDEN, "init_scale": INIT,
                    "one_step": "every question shown once, so examples = steps x questions"},
            command=f".venv/bin/python growing_networks/work/tasks/t001_booleans_three_ways.py",
            script="growing_networks/work/tasks/t001_booleans_three_ways.py",
            components=protocol.component_versions(
                ["network", "task ladder", "representation", "evaluator",
                 "experiment protocol", "verdict calculator"]),
            source="smallest-network table: growing_networks/work/tasks/smallest_networks.json",
        ))
    results = {"arms": {a: {} for a in ARMS}}
    t0 = time.time()
    for arm, (rep, rate) in ARMS.items():
        per = results["arms"][arm]
        for task in TASKS:
            mastered_by_h = {}
            for h in HIDDEN:
                runs = [run(task, rep, rate, h, s) for s in SEEDS]
                per[f"steps:{task.name}:h{h}"] = [r[0] for r in runs]
                per[f"mastered:{task.name}:h{h}"] = [int(r[0] is not None) for r in runs]
                per[f"connections:{task.name}:h{h}"] = [r[1] for r in runs]
                mastered_by_h[h] = [r[0] is not None for r in runs]
            per[f"min_hidden:{task.name}"] = [
                next((h for h in HIDDEN if mastered_by_h[h][i]), None) for i in range(len(SEEDS))]
        print(arm, "done", round(time.time() - t0), "s", flush=True)

    judged = protocol.judge(prediction, results)
    print("verdict:", judged["verdict"])
    # table
    lines = ["task      arm              mastered(h0 h1 h2 h3)  median steps at h1 | h2 | h3   min_hidden per seed"]
    for task in TASKS:
        for arm in ARMS:
            r = results["arms"][arm]
            m = [sum(r[f"mastered:{task.name}:h{h}"]) for h in HIDDEN]
            med = []
            for h in (1, 2, 3):
                v = sorted(float("inf") if s is None else s for s in r[f"steps:{task.name}:h{h}"])
                x = (v[4] + v[5]) / 2
                med.append("never" if x == float("inf") else str(int(x)))
            lines.append(f"{task.name:<12}{arm:<16}{m}  {' | '.join(med):<22} {r[f'min_hidden:{task.name}']}")
    table = "\n".join(lines)
    print(table)
    (HERE / "t001_table.txt").write_text(table + "\n")
    if not dry:
        protocol.report(EXPERIMENT_ID, results, notes="see growing_networks/work/tasks/t001_table.txt")
    else:
        (HERE / "t001_dry.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
