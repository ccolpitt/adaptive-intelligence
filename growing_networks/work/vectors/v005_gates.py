"""v005: gates (version 2 of the node vector) as protection and as a way to switch nodes off.

Each task has one gate per hidden node (gamma = sigmoid(G[h, t]), one-hot task vectors, so the gate parameters are the vectors). The gate multiplies the
node's activation. A task's gates are learned only while it is taught, then fixed. Nothing is frozen and no step size is scaled. New nodes read the inputs
and every hidden node. Arms: initial gate value g0 = -2 (gamma 0.12), 0 (0.5), +2 (0.88), and g0 = 0 with a pull on every gate toward off (strength 0.2).
Compared with the v003 arms on other seeds (the control values are medians of v003: freezing keeps 32 of 32, vector protection lam 1000 keeps 13 (random5) and 25.5 (struct6)).
Compute counts only connections whose source node is on for the task (gamma at least 0.1). Memory counts the gates, one per hidden node and task.
"""
import json, time
import numpy as np
from vgate import *
from swarm_import import protocol

EXP = "v005-gates"
SEEDS = list(range(7100, 7110))
ARMS = {"g0_m2": (-2.0, 0.0), "g0_0": (0.0, 0.0), "g0_p2": (2.0, 0.0), "g0_0_sparse": (0.0, 0.2)}
SETS = ("random5", "struct6")


def tasks(kind, seed):
    if kind == "random5":
        return random_tables(5, 32, np.random.default_rng(10_000 + seed)), 5
    return structured_tasks(np.random.default_rng(10_000 + seed))[0], 6


def main():
    pred = {"all": []}
    for ts, ref in (("random5", 13), ("struct6", 25.5)):
        pred["all"].append({"measure": "kept32", "arm": f"{ts}|g0_m2", "is": ">", "value": ref, "stat": "median"})
        pred["all"].append({"measure": "hidden32", "arm": f"{ts}|g0_m2", "is": "<", "value": {"random5": 22, "struct6": 15.5}[ts], "stat": "median"})
    if EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="vectors",
            question="Does a gate from the node vector (version 2) protect old tasks better than the step-size scaling of version 1, and does it let part of the network be switched off?",
            hypothesis="With gates starting mostly off (gamma 0.12) and nothing frozen, 32 tasks keep more tasks than vector-scaled step sizes with lam 1000 (13 of 32 random, 25.5 of 32 skills; v003 medians) and use fewer hidden nodes than freezing (22 and 15.5). Refuted if either fails.",
            prediction=pred, arms={f"{ts}|{k}": f"{ts}, g0 {v[0]}, pull to off {v[1]}" for ts in SETS for k, v in ARMS.items()},
            tasks=["random5_x32", "struct6_x32"], representation="signed, complete question lists, one output node per task", seeds=SEEDS,
            budget={"max_steps_per_task": 3000, "max_hidden": 64}, command="cd growing_networks/work/vectors && taskset -c 4 ../../../.venv/bin/python v005_gates.py",
            script="growing_networks/work/vectors/v005_gates.py", components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
            follows=["v003-protection-by-vector"]))
    res = {"arms": {}}
    for ts in SETS:
        for k, (g0, sp) in ARMS.items():
            A = res["arms"].setdefault(f"{ts}|{k}", {})
            t0 = time.time()
            for s in SEEDS:
                Y, n = tasks(ts, s)
                r, net, G = run_gated(s, Y, n, g0, sp)
                for m, sn in r["snaps"].items():
                    for kk, v in sn.items():
                        A.setdefault(f"{kk}{m}", []).append(v)
            md = lambda q: float(np.median(A[q]))
            print(f"{ts:8s} {k:12s} kept 8/16/32 {md('kept8'):.0f}/{md('kept16'):.0f}/{md('kept32'):.0f} mean acc@32 {np.mean(A['mean_acc32']):.3f} hidden {md('hidden32'):.0f} "
                  f"compute {md('compute32'):.2e} memory {md('memory32'):.0f} share of nodes on {np.mean(A['on_share32']):.2f} {time.time()-t0:.0f}s", flush=True)
    j = protocol.judge(pred, res)
    print("verdict:", j["verdict"])
    for q, p in zip(pred["all"], j["parts"]):
        print("  ", q["arm"], q["measure"], q["is"], q["value"], "->", p["verdict"], p.get("left"))
    protocol.report(EXP, res)
    json.dump(res, open("v005_results.json", "w"))


if __name__ == "__main__":
    main()
