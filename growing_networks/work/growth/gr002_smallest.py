"""gr002: which single change gets 'same' and 'different' mastered with exactly one hidden node?"""
import argparse, json
import numpy as np
from grow import *

EXP = "gr002-reach-smallest"
SEEDS = list(range(20))
TASKS = ["and", "or", "same", "different"]
ARMS = {
    "control_g000": dict(window=200),
    "wait_600": dict(window=600),
    "big_init": dict(window=200, init_scale=1.0),
    "gate": dict(window=100, gate_escape=True),
    "gate_big_init": dict(window=100, gate_escape=True, init_scale=1.0),
}
DESC = {
    "control_g000": "add node when error fell <1% in 200 steps (g000 rule), new node strengths ~N(0,0.1)",
    "wait_600": "same but wait 600 steps",
    "big_init": "g000 rule, new node strengths ~N(0,1.0)",
    "gate": "window 100, and do not add while gradient norm is growing (>1.05x its value 50 steps ago)",
    "gate_big_init": "gate rule plus new node strengths ~N(0,1.0)",
}


def one(arm, t, seed):
    task = tasks.BY_NAME[t]
    rng = np.random.default_rng(seed)
    net, steps, _ = train(task, rng, **ARMS[arm])
    return steps, net.n_hidden


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": [
        {"measure": "ok:same", "arm": "gate_big_init", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "ok:different", "arm": "gate_big_init", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "ok:and", "arm": "gate_big_init", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "ok:or", "arm": "gate_big_init", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "ok:same", "arm": "control_g000", "is": "<", "value": 0.9, "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="What single change to grow-when-stuck masters same/different with exactly one hidden node on >=9 of 10 seeds?",
            hypothesis="g000 wastes nodes because the first added node sits on a flat saddle for hundreds of steps and a second is added before it escapes. "
                       "Waiting longer, giving the new node larger starting strengths, or gating on a growing gradient should each reduce waste; gate plus big init best.",
            prediction=pred, arms=DESC, tasks=TASKS, representation=REP.key, seeds=SEEDS,
            budget={"steps": 5000, "max_hidden": 6, "rate": 0.5},
            command="cd growing_networks/work/growth && python gr002_smallest.py",
            script="growing_networks/work/growth/gr002_smallest.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["g000-grow-when-stuck", "gr001-stall-detectors"],
            source="Fahlman & Lebiere 1990 (add one node at a time); init-scale saddle escape from memory."))
    res = {"arms": {arm: {} for arm in ARMS}}
    for arm in ARMS:
        for t in TASKS:
            r = [one(arm, t, s) for s in SEEDS]
            need = NEED[t]
            res["arms"][arm][f"steps_to_mastery:{t}"] = [x[0] for x in r]
            res["arms"][arm][f"hidden:{t}"] = [x[1] for x in r]
            res["arms"][arm][f"mastered:{t}"] = [int(x[0] is not None) for x in r]
            res["arms"][arm][f"ok:{t}"] = [int(x[0] is not None and x[1] == need) for x in r]
    print(f"{'arm':<15}{'task':<11}{'mastered':<10}{'ok(min size)':<14}{'median steps':<14}{'hidden counts'}")
    for arm in ARMS:
        for t in TASKS:
            r = res["arms"][arm]
            st = sorted(np.inf if s is None else s for s in r[f"steps_to_mastery:{t}"])
            print(f"{arm:<15}{t:<11}{sum(r[f'mastered:{t}']):<10}{sum(r[f'ok:{t}']):<14}{st[len(st)//2]:<14}{np.bincount(r[f'hidden:{t}']).tolist()}")
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res)
        json.dump(res, open("gr002_results.json", "w"))


if __name__ == "__main__":
    main()
