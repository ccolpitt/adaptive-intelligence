"""v002: does wiring a new node by vector beat wiring it blindly?

32 tasks taught one after another to one network, old tasks protected by freezing in every arm (the round-three rule:
a node that something already reads is frozen; a task's own output reads every hidden node that exists when the task starts).
Only the wiring of a NEW hidden node differs:
  inputs  the node reads the inputs only (what is done today)
  all     the node reads the inputs and every hidden node
  vec     the node reads the inputs and the k=3 hidden nodes with the largest total record over the m=3 learned tasks whose
          record (cosine) points most like the stuck task's own current attributions
Task sets (representation: signed, +1/-1, complete question lists, one output node per task):
  random5   32 random truth tables of 5 inputs (unrelated tasks)
  struct6   32 tasks of three skills on 6 inputs (logic on a, logic on b, arithmetic and comparison of the 3-bit numbers a and b), shuffled
Two budgets: no limit on hidden nodes (64), and a limit (random5: 12, struct6: 8) under which a task that needs more nodes than are left
must be learned from the nodes there are, or is not learned in 1000 steps.
"""
import argparse, json, sys, time
import numpy as np
from vrun import *
from swarm_import import protocol

EXP = "v002-wiring-by-vector"
SEEDS = list(range(6000, 6010))
CONDS = {"random5_free": ("random5", 64, 3000), "struct6_free": ("struct6", 64, 3000),
         "random5_cap": ("random5", 12, 1000), "struct6_cap": ("struct6", 8, 1000)}
WIRINGS = ("inputs", "all", "vec")


def tasks(kind, seed):
    if kind == "random5":
        return random_tables(5, 32, np.random.default_rng(10_000 + seed)), 5
    Y, _ = structured_tasks(np.random.default_rng(10_000 + seed))
    return Y, 6


def one(cond, wiring, seed):
    kind, cap, ms = CONDS[cond]
    Y, n = tasks(kind, seed)
    r, net = run_sequence(seed, Y, n, wiring=wiring, protection="freeze", hmax=cap, max_steps=ms)
    out = {}
    for m, sn in r["snaps"].items():
        for k, v in sn.items():
            out[f"{k}{m}"] = v
    steps = [row["steps"] if row["steps"] is not None else ms for row in r["rows"]]
    out["mean_steps"] = float(np.mean(steps))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    res = {"arms": {}}
    for c in CONDS:
        for w in WIRINGS:
            res["arms"][f"{c}|{w}"] = {}
    pred = {"all": []}
    for c in CONDS:
        # tasks learned: vector wiring learns at least as many tasks as wiring to everything, and more than inputs only, where nodes are limited
        pred["all"].append({"measure": "learned_when_taught32", "arm": f"{c}|vec", "is": ">=", "than_arm": f"{c}|all", "stat": "median"})
    for c in ("random5_cap", "struct6_cap"):
        pred["all"].append({"measure": "learned_when_taught32", "arm": f"{c}|vec", "is": ">", "than_arm": f"{c}|inputs", "stat": "median"})
    for c in ("random5_free", "struct6_free"):
        # work: vector wiring costs less compute than wiring to everything
        pred["all"].append({"measure": "compute32", "arm": f"{c}|vec", "is": "<", "than_arm": f"{c}|all", "stat": "median"})
        pred["all"].append({"measure": "hidden32", "arm": f"{c}|vec", "is": "<", "than_arm": f"{c}|inputs", "stat": "median"})
    if not a.dry and EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="vectors",
            question="When a task stalls and a node is added, does connecting the new node to the hidden nodes that earlier, related tasks lean on beat connecting it to the inputs only, and beat connecting it to everything?",
            hypothesis="Vector wiring learns at least as many of 32 tasks as wiring to everything, and more than inputs-only wiring when hidden nodes are limited; with no limit it ends with fewer hidden nodes than inputs-only wiring and spends less compute than wiring to everything. Refuted (as in the brief) if vector wiring does no better than wiring to everything.",
            prediction=pred,
            arms={f"{c}|{w}": f"task set {CONDS[c][0]}, at most {CONDS[c][1]} hidden nodes, new nodes read {w}" for c in CONDS for w in WIRINGS},
            tasks=["random5_x32", "struct6_x32"], representation="signed, complete question lists, one output node per task",
            seeds=SEEDS, budget={"max_steps_per_task": "3000 (1000 where nodes are limited)", "stall_window": 100, "rate": 0.5},
            command="cd growing_networks/work/vectors && taskset -c 4 ../../../.venv/bin/python v002_wiring.py",
            script="growing_networks/work/vectors/v002_wiring.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
            follows=["v001-record-against-ablation"]))
    for c in CONDS:
        t0 = time.time()
        for w in WIRINGS:
            A = res["arms"][f"{c}|{w}"]
            for s in SEEDS:
                o = one(c, w, s)
                for k, v in o.items():
                    A.setdefault(k, []).append(v)
            md = lambda k: float(np.median(A[k]))
            print(f"{c:13s} {w:7s} learned@32 {md('learned_when_taught32'):.1f} kept {md('kept32'):.1f} hidden {md('hidden32'):.0f} (8: {md('hidden8'):.0f}, 16: {md('hidden16'):.0f}) "
                  f"steps/task {md('mean_steps'):.0f} compute {md('compute32'):.2e} memory {md('memory32'):.0f} conn {md('connections32'):.0f}", flush=True)
        json.dump(res, open("v002_partial.json", "w"))
    # combined work against the inputs-only arm of the same run (0.6 compute, 0.4 memory)
    for c in CONDS:
        ref = res["arms"][f"{c}|inputs"]
        for w in WIRINGS:
            A = res["arms"][f"{c}|{w}"]
            A["work32"] = [0.6 * a / b + 0.4 * c2 / d for a, b, c2, d in zip(A["compute32"], ref["compute32"], A["memory32"], ref["memory32"])]
            print(c, w, "combined work vs inputs-only (median of per-run ratios):", round(float(np.median(A["work32"])), 3))
    if not a.dry:
        j = protocol.judge(pred, res)
        print("verdict:", j["verdict"])
        for q, p in zip(pred["all"], j["parts"]):
            print("  ", q["arm"], q["measure"], q["is"], q.get("than_arm", q.get("value")), "->", p["verdict"], p.get("left"), p.get("right"))
        protocol.report(EXP, res)
        json.dump(res, open("v002_results.json", "w"))


if __name__ == "__main__":
    main()
