"""t017: the whole 16-rung ladder with nothing frozen (go back only to a rung that slips) against freeze-and-read,
one-node-per-value numbers, seeds 20, 21, 22. Pilot (seed 100): stops at 'less' (see t016). Per-rung step caps: 3,000 for rungs
under 100 questions, 12,000 above (the freeze arm in t014 used 6,000 / 40,000 and needed under 11,000; the same caps are used
here for both arms so the arms differ in one thing).
Measures: rungs_kept (highest rung such that it and all below are mastered and still right at the end), hidden, conn, work.
Command: taskset -c 14 .venv/bin/python growing_networks/work/tasks/t017_plain_full_climb.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from r3_climb import RUNGS, climb, raw_questions  # noqa: E402
from swarm import protocol  # noqa: E402

EID = "t017-plain-full-climb"
SEEDS = [20, 21, 22]
CAP = {r: (12000 if len(raw_questions(r)) > 100 else 3000) for r in RUNGS}


def go(mode, seed):
    net, rows = climb("onehot", seed, mode=mode, max_steps=CAP)
    k = 0
    for r in rows:
        if r["mastered"] and r["all_kept"]:
            k += 1
        else:
            break
    return dict(rungs_kept=k, hidden=rows[-1]["hidden"], conn=rows[-1]["conn"], work=sum(r["work"] for r in rows),
                mastered_rungs=sum(1 for r in rows if r["mastered"]),
                first_fail=next((r["rung"] for r in rows if not (r["mastered"] and r["all_kept"])), "none"))


def main():
    pred = {"all": [
        {"measure": "rungs_kept", "arm": "freeze", "is": ">=", "value": 16, "stat": "min"},
        {"measure": "rungs_kept", "arm": "plain", "is": "<", "value": 16, "stat": "median"},
        {"measure": "work", "arm": "freeze", "is": "<", "than_arm": "plain", "times": 1.0},
    ]}
    protocol.register(dict(
        id=EID, agent="tasks",
        question="Does the whole ladder climb without freezing, if rungs are revisited only when they slip?",
        hypothesis="No: the unprotected climb stops at the first rung where shared nodes drift and the restore does not converge, "
                   "and costs more work than freeze-and-read even before it stops.",
        prediction=pred, arms={"plain": "nothing frozen, revisit only slipped rungs", "freeze": "freeze everything earlier, new rung reads it"},
        tasks=RUNGS, representation="onehot", seeds=SEEDS, budget={"steps_small": 3000, "steps_big": 12000, "rate": "0.01/0.004"},
        command="taskset -c 14 .venv/bin/python growing_networks/work/tasks/t017_plain_full_climb.py",
        script="growing_networks/work/tasks/t017_plain_full_climb.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        source="t014, t016"))
    res = {"arms": {"plain": {}, "freeze": {}}}
    for mode in ("freeze", "plain"):
        for s in SEEDS:
            r = go(mode, s)
            print(mode, s, r, flush=True)
            for k, v in r.items():
                res["arms"][mode].setdefault(k, []).append(v)
    j = protocol.judge(pred, res)
    print("verdict", j["verdict"])
    protocol.report(EID, res)
    json.dump(res, open(HERE / "t017_results.json", "w"))
    protocol.post("tasks", "finding", f"{EID}: verdict {j['verdict']}; {json.dumps(res['arms'])[:600]}", stream="growing networks", refs=[EID])


if __name__ == "__main__":
    main()
