"""l002: one output per task, or one signal input saying which task is asked?

Same strategy (two-tasks-revisit: gradient steps with old tasks mixed in at weight 0.25,
introduce the next task when the current is mastered, grow a node when stalled), same
tasks, only the layout of the shared network differs. 6 task pairs x 10 seeds per arm.

    taskset -c 11 .venv/bin/python growing_networks/work/language/l002_layouts.py [--dry]
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.core import representations, tasks
from growing_networks.work.language import gnlang
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l002-one-output-per-task-or-a-signal"
PAIRS = [(tasks.AND, tasks.SAME), (tasks.SAME, tasks.AND), (tasks.OR, tasks.DIFFERENT),
         (tasks.DIFFERENT, tasks.OR), (tasks.AND, tasks.OR), (tasks.SAME, tasks.DIFFERENT)]
SEEDS = list(range(10))
STEPS = 6000
ARMS = {"per_task_outputs": "one output node per task",
        "task_signal": "one shared output; one extra input per task, +1 for the task being asked and 0 for the others"}
PRED = {"all": [
    {"measure": "mastered_all", "arm": "per_task_outputs", "is": ">=", "value": 0.9, "stat": "mean"},
    {"measure": "steps", "arm": "per_task_outputs", "is": "<", "than_arm": "task_signal", "times": 1.0}]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    if not a.dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="language",
            question="When several tasks share one network, is an output node per task cheaper than one output "
                     "plus a signal input that says which task is asked?",
            hypothesis="With a signal input the network must use the signal to switch between functions, which needs "
                       "hidden nodes even for tasks that need none alone; an output per task lets each task use its "
                       "own connections. So the output-per-task layout masters both tasks in fewer steps.",
            prediction=PRED, arms=ARMS, tasks=sorted({t.key for p in PAIRS for t in p}),
            representation="signed@0.1", seeds=SEEDS, budget={"steps": STEPS},
            command="taskset -c 11 .venv/bin/python growing_networks/work/language/l002_layouts.py",
            script="growing_networks/work/language/l002_layouts.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                    "experiment protocol", "verdict calculator"])))
    base = gnlang.load(HERE / "strategies" / "two-tasks-revisit.json")
    res = {"arms": {k: {"steps": [], "mastered_all": [], "hidden": [], "connections": [], "kept": []} for k in ARMS}}
    for arm in ARMS:
        s = json.loads(json.dumps(base)); s["network"]["layout"] = arm
        if arm == "task_signal":     # the setup joins every input (signals included) to the output
            s["setup"][0]["do"][0]["add_connection"]["on"] = {"pairs": {"from": "inputs", "to": "outputs"}}
        for A, B in PAIRS:
            for seed in SEEDS:
                r = gnlang.run(s, [A, B], representations.SIGNED, seed, {"steps": STEPS})
                R = res["arms"][arm]
                R["steps"].append(r["steps_to_mastery"]); R["mastered_all"].append(r["mastered"])
                R["hidden"].append(r["hidden"]); R["connections"].append(r["connections"])
                R["kept"].append(min(r["final_scores"].values()))
    for arm in ARMS:
        R = res["arms"][arm]
        st = sorted(float("inf") if x is None else x for x in R["steps"])
        print(f"{arm:<18} mastered both {sum(R['mastered_all'])}/{len(R['steps'])}  median steps {st[len(st)//2]}  "
              f"hidden mean {sum(R['hidden'])/len(R['hidden']):.2f}  connections mean {sum(R['connections'])/len(R['connections']):.1f}")
    j = protocol.judge(PRED, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXPERIMENT_ID, res, notes="6 ordered task pairs x 10 seeds per arm; lists run pair by pair, seed by seed")

if __name__ == "__main__":
    main()
