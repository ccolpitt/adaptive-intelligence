"""t007: do brackets fail for lack of room or for bad training?

Task: e_brackets (486 questions, 17 one-node-per-value inputs, 12 answer nodes, identity outputs,
right when every answer node has the right sign; exact). Seeds 10..14. Pilots (seeds 100, 101, not in
this list) chose the step sizes and budgets below (see notes.md).

Arms (all start from normal(0, 0.5) strengths, full-batch, one step shows every question once):
  plain_t005      plain descent, 32 hidden in one layer, step 0.1, 5,000 steps (round one's setting)
  plain_long      the same, 60,000 steps
  adam_wide       Adam (a per-strength step size), 128 hidden in one layer, step 0.01, 20,000 steps
  adam_64_one     Adam, 64 hidden in one layer, step 0.01, 60,000 steps
  adam_32x32      Adam, two layers of 32 (64 hidden), step 0.003, 60,000 steps
  adam_16x16x16   Adam, three layers of 16 (48 hidden), step 0.003, 60,000 steps
Measures per seed: mastered (0/1), share of questions right at the end, steps to mastery (None if never).
Every network that reaches mastery is rebuilt as a core Network and scored by the unchanged core evaluator.

Run: python growing_networks/work/tasks/t007_brackets_room_or_training.py
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from common import *  # noqa: E402,F401,F403
import fastnet  # noqa: E402
import ladder_v1 as L  # noqa: E402
from t005_ladder_difficulty import Rep  # noqa: E402
from swarm import protocol  # noqa: E402

EXPERIMENT_ID = "t007-brackets-room-or-training"
SEEDS = list(range(10, 15))
ARMS = {
    "plain_t005": dict(hidden=[32], opt="gd", rate=0.1, steps=5000),
    "plain_long": dict(hidden=[32], opt="gd", rate=0.1, steps=60000),
    "adam_wide": dict(hidden=[128], opt="adam", rate=0.01, steps=20000),
    "adam_64_one": dict(hidden=[64], opt="adam", rate=0.01, steps=60000),
    "adam_32x32": dict(hidden=[32, 32], opt="adam", rate=0.003, steps=60000),
    "adam_16x16x16": dict(hidden=[16, 16, 16], opt="adam", rate=0.003, steps=60000),
}


def main():
    prediction = {"all": [
        # round one's setting reproduces: not mastered
        {"measure": "mastered", "arm": "plain_t005", "is": "<=", "value": 0.0, "stat": "mean"},
        # more room, a better step rule: mastered. So room existed.
        {"measure": "mastered", "arm": "adam_wide", "is": ">=", "value": 0.8, "stat": "mean"},
        {"measure": "mastered", "arm": "adam_32x32", "is": ">=", "value": 0.8, "stat": "mean"},
        # the same 64 hidden nodes in ONE layer do not do it in the budget: depth, not count, matters
        {"measure": "mastered", "arm": "adam_64_one", "is": "<=", "value": 0.4, "stat": "mean"},
        # a longer run of plain descent does not master it either (but gets most of the way)
        {"measure": "mastered", "arm": "plain_long", "is": "<=", "value": 0.4, "stat": "mean"},
        {"measure": "share", "arm": "plain_long", "is": ">=", "value": 0.85, "stat": "mean"},
        # 48 hidden in three layers of 16: mastered on at least 2 of 5
        {"measure": "mastered", "arm": "adam_16x16x16", "is": ">=", "value": 0.4, "stat": "mean"},
    ]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="Do expressions with brackets (486 questions) fail under plain training because the network has no room, or because of how it was trained?",
            hypothesis="Room exists at the sizes round one tried: with a per-strength step rule (Adam) and more steps, "
                       "networks of 64 to 128 hidden nodes master every bracket question. Round one's plain descent "
                       "with 5,000 steps is simply too short.",
            prediction=prediction,
            arms={k: json.dumps(v) for k, v in ARMS.items()},
            tasks=["e_brackets"], representation="one_hot", seeds=SEEDS,
            budget={k: v["steps"] for k, v in ARMS.items()},
            command=".venv/bin/python growing_networks/work/tasks/t007_brackets_room_or_training.py",
            script="growing_networks/work/tasks/t007_brackets_room_or_training.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        ))
    task = L.BRACKETS
    rep = Rep(task, "one_hot")
    x, y = rep.inputs(task), rep.targets(task)
    res = {"arms": {a: {"mastered": [], "share": [], "steps": [], "core_checked": []} for a in ARMS}}
    t0 = time.time()
    for s in SEEDS:
        for a, cfg in ARMS.items():
            net = fastnet.Net(rep.width, cfg["hidden"], task.n_outputs, np.random.default_rng(s), 0.5)
            st, _ = fastnet.train(net, x, y, cfg["rate"], cfg["steps"], opt=cfg["opt"], check_every=50)
            r = res["arms"][a]
            r["mastered"].append(int(st is not None))
            r["share"].append(float(net.ok(x, y).mean()))
            r["steps"].append(st)
            r["core_checked"].append(bool(evaluator.score(net.to_core(), task, rep)["mastered"]) if st else None)
            print(f"seed {s} {a:<14} mastered {st} share {r['share'][-1]:.3f} core {r['core_checked'][-1]} {time.time()-t0:.0f}s", flush=True)
        (HERE / "t007_partial.json").write_text(json.dumps(res))
    judged = protocol.judge(prediction, res)
    print("verdict:", judged["verdict"])
    lines = []
    for a in ARMS:
        r = res["arms"][a]
        stp = [v for v in r["steps"] if v]
        lines.append(f"{a:<14} mastered {sum(r['mastered'])}/5  mean share {np.mean(r['share']):.3f}  steps {r['steps']}  core agrees {r['core_checked']}")
    (HERE / "t007_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not dry:
        protocol.report(EXPERIMENT_ID, res, notes="table t007_table.txt")


if __name__ == "__main__":
    main()
