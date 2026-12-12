"""v003: does protecting by vector beat freezing?

Tasks are taught one after another, 8, 16 and 32 of them (read off the same run), on one network; new nodes read the inputs and every hidden node
(the same in every arm), and a task's own output reads every hidden node that exists when the task starts. Only the protection differs:
  none      nothing protected (every connection into a hidden node may change for every task)
  freeze    a hidden node that something already reads is frozen for good (round three's rule; the control)
  vec_100, vec_1000, vec_10000
            nothing frozen. Each hidden node's step size is divided by (1 + lam * r), where r in [0, 1] is the largest, over the other tasks already
            taught, of the node's record for that task divided by the largest record any node has for it (lam = 100, 1000, 10000).
            Nodes added during the task are fully open for it.
  vec_task_1000
            as vec_1000, and each step to a node is also scaled by 0.2 + 0.8 * (its running attribution for the task being taught / the largest).
Task sets: random5 (32 random truth tables of 5 inputs) and struct6 (three skills on 6 inputs, shuffled), signed code, complete question lists.
Measures: tasks learned when taught, tasks kept (accuracy exactly 1 at the end of each stage), mean accuracy over the tasks taught so far, hidden nodes,
compute (multiplications actually performed in training and in the stage test), memory (stored numbers, with the vectors where an arm uses them), and
the combined figure 0.6 C/C_ref + 0.4 M/M_ref against the freeze arm of the same run.
"""
import argparse, json, sys, time
import numpy as np
from vrun import *
from swarm_import import protocol

EXP = "v003-protection-by-vector"
SEEDS = list(range(7000, 7010))
ARMS = {"none": dict(protection="none"), "freeze": dict(protection="freeze"),
        "vec_100": dict(protection="vec", lam=100.0), "vec_1000": dict(protection="vec", lam=1000.0), "vec_10000": dict(protection="vec", lam=10000.0),
        "vec_task_1000": dict(protection="vec_task", lam=1000.0, floor=0.2)}
SETS = ("random5", "struct6")


def tasks(kind, seed):
    if kind == "random5":
        return random_tables(5, 32, np.random.default_rng(10_000 + seed)), 5
    return structured_tasks(np.random.default_rng(10_000 + seed))[0], 6


def main():
    ap = argparse.ArgumentParser(); a = ap.parse_args()
    pred = {"all": []}
    for ts in SETS:
        # the brief's refutation test: protection by vector keeps tasks no better than plain training
        pred["all"].append({"measure": "kept32", "arm": f"{ts}|vec_1000", "is": ">", "than_arm": f"{ts}|none", "stat": "median"})
        # the person's expectation: open weights keep as many tasks as freezing and need fewer hidden nodes
        pred["all"].append({"measure": "kept32", "arm": f"{ts}|vec_10000", "is": ">=", "than_arm": f"{ts}|freeze", "stat": "median"})
        pred["all"].append({"measure": "hidden32", "arm": f"{ts}|vec_10000", "is": "<", "than_arm": f"{ts}|freeze", "stat": "median"})
    if EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="vectors",
            question="Instead of freezing a node for good, does scaling how easily it can change by how little other tasks lean on it (read from its vector) keep as many tasks as freezing, with fewer hidden nodes or less work?",
            hypothesis="Protection by vector keeps more tasks than no protection (median tasks kept out of 32 higher). The person's expectation, tested separately: with a strong setting (lam 10000) it keeps at least as many of 32 tasks as freezing and ends with fewer hidden nodes. The brief says the idea is refuted if protection by vector keeps tasks no better than plain training.",
            prediction=pred, arms={f"{ts}|{k}": f"{ts}, {v}" for ts in SETS for k, v in ARMS.items()},
            tasks=["random5_x32", "struct6_x32"], representation="signed, complete question lists, one output node per task",
            seeds=SEEDS, budget={"max_steps_per_task": 3000, "max_hidden": 64, "stall_window": 100, "rate": 0.5},
            command="cd growing_networks/work/vectors && taskset -c 4 ../../../.venv/bin/python v003_protection.py", script="growing_networks/work/vectors/v003_protection.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]), follows=["v002-wiring-by-vector"]))
    res = {"arms": {}}
    for ts in SETS:
        for k, kw in ARMS.items():
            A = res["arms"].setdefault(f"{ts}|{k}", {})
            t0 = time.time()
            for s in SEEDS:
                Y, n = tasks(ts, s)
                kw2 = dict(kw); pr = kw2.pop("protection")
                r, net = run_sequence(s, Y, n, wiring="all", protection=pr, **kw2)
                for m, sn in r["snaps"].items():
                    for kk, v in sn.items():
                        A.setdefault(f"{kk}{m}", []).append(v)
                A.setdefault("mean_steps", []).append(float(np.mean([row["steps"] if row["steps"] is not None else 3000 for row in r["rows"]])))
            md = lambda q: float(np.median(A[q]))
            print(f"{ts:8s} {k:14s} kept 8/16/32: {md('kept8'):.0f}/{md('kept16'):.0f}/{md('kept32'):.0f}  mean acc@32 {np.mean(A['mean_acc32']):.3f}  learned@32 {md('learned_when_taught32'):.0f}  hidden 8/16/32: {md('hidden8'):.0f}/{md('hidden16'):.0f}/{md('hidden32'):.0f}  "
                  f"compute {md('compute32'):.2e} memory {md('memory32'):.0f}  steps/task {md('mean_steps'):.0f} {time.time()-t0:.0f}s", flush=True)
    for ts in SETS:
        ref = res["arms"][f"{ts}|freeze"]
        for k in ARMS:
            A = res["arms"][f"{ts}|{k}"]
            for m in (8, 16, 32):
                A[f"work{m}"] = [0.6 * c / rc + 0.4 * mm / rm for c, rc, mm, rm in zip(A[f"compute{m}"], ref[f"compute{m}"], A[f"memory{m}"], ref[f"memory{m}"])]
            print(ts, k, "combined work vs freeze at 8/16/32 (median of per-run ratios):", [round(float(np.median(A[f"work{m}"])), 2) for m in (8, 16, 32)])
    j = protocol.judge(pred, res)
    print("verdict:", j["verdict"])
    for q, p in zip(pred["all"], j["parts"]):
        print("  ", q["arm"], q["measure"], q["is"], q.get("than_arm"), "->", p["verdict"], p.get("left"), p.get("right"))
    protocol.report(EXP, res)
    json.dump(res, open("v003_results.json", "w"))


if __name__ == "__main__":
    main()
