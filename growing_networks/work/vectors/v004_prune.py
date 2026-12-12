"""v004: can the record say which of a learned task's reads of hidden nodes are not needed?

After each task is learned (freezing protects old tasks; new nodes read the inputs and every hidden node), remove the largest group of that task's
connections from hidden nodes to its output that leaves the task still learned (accuracy 1), found by bisection (each trial is one counted forward pass),
taking the connections in ascending order of
  record      the node's vector entry for this task (the idea under test),
  magnitude   the connection's absolute strength (a cheap rival that needs no record),
  random      a random order (the control: how much can be removed whatever the order).
No retraining after removing. Task sets: random5 and struct6 as in v002. Besides tasks kept, hidden nodes, connections left and work, on struct6 the
read set of a task (the hidden nodes its output still reads) is compared between tasks of the same skill and of different skills (Jaccard overlap).
"""
import json, time
import numpy as np
from vrun import *
from swarm_import import protocol

EXP = "v004-prune-by-record"
SEEDS = list(range(9000, 9010))
ARMS = {"none": None, "record": "record", "magnitude": "magnitude", "random": "random"}
SETS = ("random5", "struct6")


def tasks(kind, seed):
    if kind == "random5":
        return random_tables(5, 32, np.random.default_rng(10_000 + seed)), 5, None
    Y, sk = structured_tasks(np.random.default_rng(10_000 + seed))
    return Y, 6, sk


def jaccard_gap(net, skill):
    sets = [set(h for h in range(net.H) if net.M[net.h_idx(h), net.o_idx(t)]) for t in range(net.K)]
    same, diff = [], []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = len(sets[i] | sets[j])
            if u == 0:
                continue
            (same if skill[i] == skill[j] else diff).append(len(sets[i] & sets[j]) / u)
    return float(np.mean(same) - np.mean(diff)) if same and diff else 0.0


def main():
    pred = {"all": []}
    for ts in SETS:
        pred["all"].append({"measure": "removed32", "arm": f"{ts}|record", "is": ">", "than_arm": f"{ts}|random", "times": 1.25, "stat": "median"})
        pred["all"].append({"measure": "kept32", "arm": f"{ts}|record", "is": ">=", "value": 32, "stat": "min"})
        pred["all"].append({"measure": "compute32", "arm": f"{ts}|record", "is": "<", "than_arm": f"{ts}|none", "times": 0.9, "stat": "median"})
    if EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="vectors",
            question="Does a node's record for a task say which of the task's reads of hidden nodes can be removed without losing the task?",
            hypothesis="Taking a learned task's hidden-to-output connections in ascending order of the record, at least 25 percent more can be removed (median over 10 runs) than taking them in random order, with every task still kept; and the whole run then uses under 0.9 of the compute of the unpruned run. Refuted if the record removes no more than a random order does.",
            prediction=pred, arms={f"{ts}|{k}": f"{ts}, order of removal {k}" for ts in SETS for k in ARMS}, tasks=["random5_x32", "struct6_x32"],
            representation="signed, complete question lists, one output node per task", seeds=SEEDS, budget={"max_steps_per_task": 3000, "max_hidden": 64},
            command="cd growing_networks/work/vectors && taskset -c 4 ../../../.venv/bin/python v004_prune.py", script="growing_networks/work/vectors/v004_prune.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]), follows=["v002-wiring-by-vector"]))
    res = {"arms": {}}
    for ts in SETS:
        for k, pr in ARMS.items():
            A = res["arms"].setdefault(f"{ts}|{k}", {})
            t0 = time.time()
            for s in SEEDS:
                Y, n, sk = tasks(ts, s)
                r, net = run_sequence(s, Y, n, wiring="all", protection="freeze", prune=pr)
                for kk, v in r["snaps"][32].items():
                    A.setdefault(f"{kk}32", []).append(v)
                if sk is not None:
                    A.setdefault("jaccard_gap", []).append(jaccard_gap(net, sk))
            md = lambda q: float(np.median(A[q]))
            print(f"{ts:8s} {k:10s} kept {md('kept32'):.0f} hidden {md('hidden32'):.0f} connections {md('connections32'):.0f} removed {md('removed32'):.0f} compute {md('compute32'):.3e} memory {md('memory32'):.0f}"
                  + (f" same-minus-different-skill overlap of read sets {md('jaccard_gap'):.3f}" if 'jaccard_gap' in A else "") + f" {time.time()-t0:.0f}s", flush=True)
    for ts in SETS:
        ref = res["arms"][f"{ts}|none"]
        for k in ARMS:
            A = res["arms"][f"{ts}|{k}"]
            A["work32"] = [0.6 * c / rc + 0.4 * m / rm for c, rc, m, rm in zip(A["compute32"], ref["compute32"], A["memory32"], ref["memory32"])]
            print(ts, k, "combined work vs unpruned:", round(float(np.median(A["work32"])), 3))
    j = protocol.judge(pred, res)
    print("verdict:", j["verdict"])
    for q, p in zip(pred["all"], j["parts"]):
        print("  ", q["arm"], q["measure"], q["is"], q.get("than_arm", q.get("value")), "->", p["verdict"], p.get("left"), p.get("right"))
    protocol.report(EXP, res)
    json.dump(res, open("v004_results.json", "w"))


if __name__ == "__main__":
    main()
