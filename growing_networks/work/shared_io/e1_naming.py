"""s001: which way of naming the task lets ONE shared yes/no output node serve 8 and 16 logic tasks?

Run:  taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e1_naming.py
(resumable: rows are appended to e1_runs.jsonl; re-run to continue; --report writes the record)
Protocol (channels, codes, arms, work): see the docstring of sio.py.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
import sio
from swarm import protocol

EID = "s001-name-the-task"
ARMS = ["sep", "inputs", "gate", "gates", "vector", "vectors"]
SIZES = {8: [4, 6, 8, 12], 16: [6, 8, 12, 16]}
SEEDS = list(range(10))
MAX_STEPS, LR = 1000, 0.1
OUT = HERE / "e1_runs.jsonl"


def done_keys():
    if not OUT.exists(): return set()
    return {(r["n"], r["H"], r["arm"], r["seed"]) for r in map(json.loads, OUT.read_text().splitlines())}


def run():
    done = done_keys()
    for n in (8, 16):
        tasks = sio.TASKS8 if n == 8 else sio.TASKS16
        X, Y, tid, w = sio.pack(tasks)
        for H in SIZES[n]:
            for arm in ARMS:
                for seed in SEEDS:
                    if (n, H, arm, seed) in done: continue
                    net = sio.Net(arm, n, seed, hid=H)
                    r = sio.train(net, X, Y, tid, w, lr=LR, max_steps=MAX_STEPS)
                    acc_soft, _ = sio.evaluate(net, X, Y, tid, hard=False)
                    acc_hard, _ = sio.evaluate(net, X, Y, tid, hard=True)
                    row = dict(n=n, H=H, arm=arm, seed=seed, steps=r["steps"], compute=r["compute"],
                               memory=net.n_params(), learned_hard=int((acc_hard == 1).sum()),
                               learned_soft=int((acc_soft == 1).sum()),
                               fire=float(sio.firing_share(net, tid).mean()))
                    with OUT.open("a") as f: f.write(json.dumps(row) + "\n")
    print("all runs done")


def table():
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    import statistics as st
    print("n  H  arm      all-learned  learned(mean)  steps(med)  compute(med,1e6)  memory  fire  Work-vs-sep")
    for n in (8, 16):
        for H in SIZES[n]:
            ref = [r for r in rows if r["n"] == n and r["H"] == H and r["arm"] == "sep" and r["learned_hard"] == n]
            for arm in ARMS:
                rs = [r for r in rows if r["n"] == n and r["H"] == H and r["arm"] == arm]
                if not rs: continue
                ok = [r for r in rs if r["learned_hard"] == n]
                allok = len(ok)
                med = lambda k, q: st.median([r[k] for r in q]) if q else float("nan")
                work = float("nan")
                if ref and ok:
                    work = 0.6 * med("compute", ok) / med("compute", ref) + 0.4 * rs[0]["memory"] / ref[0]["memory"]
                print(f"{n:<3}{H:<3}{arm:<9}{allok:>2}/{len(rs):<9}{st.mean(r['learned_hard'] for r in rs):>8.2f}"
                      f"{med('steps', rs):>13.0f}{med('compute', rs)/1e6:>15.2f}{rs[0]['memory']:>9}{st.mean(r['fire'] for r in rs):>7.2f}{work:>9.2f}")


def prediction():
    P = []
    # signed task multipliers learn everything the control does at a small size
    P.append({"measure": "learned_n8_h4", "arm": "gates", "is": ">=", "value": 8, "stat": "min"})
    P.append({"measure": "learned_n8_h4", "arm": "sep", "is": ">=", "value": 8, "stat": "min"})
    # unsigned multipliers (cannot flip a node's sign) need more nodes than signed ones
    P.append({"measure": "learned_n8_h4", "arm": "gate", "is": "<", "value": 8, "stat": "median"})
    P.append({"measure": "learned_n8_h4", "arm": "vector", "is": "<", "value": 8, "stat": "median"})
    P.append({"measure": "learned_n16_h6", "arm": "gates", "is": ">=", "value": 16, "stat": "min"})
    P.append({"measure": "learned_n16_h6", "arm": "gate", "is": "<", "value": 16, "stat": "median"})
    # switched-off nodes are real: unsigned gate arm leaves at most 0.7 of the nodes on
    P.append({"measure": "fire_n16_h12", "arm": "gate", "is": "<", "value": 0.7, "stat": "median"})
    # the shared-output signed gate costs less compute than the added-input arm
    P.append({"measure": "compute_n16_h12", "arm": "gates", "is": "<", "than_arm": "inputs"})
    return {"all": P}


def results_dict():
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    res = {"arms": {a: {} for a in ARMS}}
    for r in rows:
        a = res["arms"][r["arm"]]
        a.setdefault(f"learned_n{r['n']}_h{r['H']}", []).append(r["learned_hard"])
        a.setdefault(f"fire_n{r['n']}_h{r['H']}", []).append(r["fire"])
        a.setdefault(f"compute_n{r['n']}_h{r['H']}", []).append(r["compute"])
        a.setdefault(f"steps_n{r['n']}_h{r['H']}", []).append(r["steps"])
    return res


def register():
    protocol.register(dict(
        id=EID, agent="shared-io",
        question="Can ONE shared yes/no output node serve 8 and 16 logic tasks, and which way of naming the task lets it?",
        hypothesis="An input can only add to a hidden node's total, so a shared output with the task as extra inputs is the weakest "
                   "way to name a task. A multiplier per hidden node (a gate) lets the same node serve different tasks; one that can be "
                   "negative also lets a node flip its meaning, so it should need no more hidden nodes than the output-per-task control. "
                   "A multiplier that is only 0..1 cannot flip, so it should need more hidden nodes.",
        prediction=prediction(),
        arms={"sep": "control: one output node per task, no instruction channel",
              "inputs": "task as one extra input node per task, one shared output",
              "gate": "learned number per (task, hidden node), sigmoid, multiplies the hidden node's output; one shared output",
              "gates": "as gate but tanh (may be negative)",
              "vector": "learned vector per task and per node, sigmoid(e.z + theta) is the multiplier",
              "vectors": "as vector but tanh"},
        tasks=[t.name for t in sio.TASKS16], representation="logic bits +1/-1 (0 = absent input), cross-entropy on one logit, answer = logit>0",
        seeds=SEEDS, budget=dict(max_steps=MAX_STEPS, lr=LR, optimiser="Adam full batch", sizes=SIZES),
        command="taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e1_naming.py && ... --report",
        script="growing_networks/work/shared_io/e1_naming.py",
        components=protocol.component_versions([]),
        source="wiki/Node vectors and steering.md; wiki/Channels and shared outputs.md; l002",
    ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", action="store_true"); ap.add_argument("--report", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.register: register()
    elif a.table: table()
    elif a.report:
        res = results_dict(); print(protocol.judge(prediction(), res)["verdict"])
        protocol.report(EID, res, notes="Raw rows: growing_networks/work/shared_io/e1_runs.jsonl")
    else: run()
