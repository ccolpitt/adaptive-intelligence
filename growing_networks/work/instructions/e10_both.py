"""i010-gate-and-inputs: the instruction as extra inputs is the most accurate arm (i003, i008, i009) but switches no neuron off (twice the compute of gates).
Arm 'both' gives the instruction to the hidden neurons as inputs AND as a gate (direct gate). Does it keep the input arm's accuracy with less compute?
Settings: four-input logic with 50 trained of 144 (30 held back, H 48); number tasks (offset as one number) with 20 and 30 trained of 40 (10 held back, H 32). 10 runs, seeds 1000 to 1009; at least 1000 steps.
Run: taskset -c 11 .venv/bin/python growing_networks/work/instructions/e10_both.py [--register|--table|--report]"""
import sys, argparse, statistics as st, numpy as np
from expkit import *
import inst, e7_numbercode as e7
EID = "i010-gate-and-inputs"; OUT = HERE / "e10_runs.jsonl"; SEEDS = list(range(1000, 1010))
SETS = {"logic4_n50": (lambda: inst.logic_family(inst.BASES4, 4, True, 11), 30, 50, 48), "number_n20": (lambda: e7.recode(inst.number_family(11), "scalar"), 10, 20, 32), "number_n30": (lambda: e7.recode(inst.number_family(11), "scalar"), 10, 30, 32)}
ARMS = ["direct", "input", "both"]


def prediction():
    return {"all": [{"measure": "acc", "arm": "number_n30_both", "is": ">", "than_arm": "number_n30_direct", "times": 1.05}, {"measure": "compute", "arm": "number_n30_both", "is": "<", "than_arm": "number_n30_input", "times": 1.0},
                    {"measure": "acc", "arm": "logic4_n50_both", "is": ">", "than_arm": "logic4_n50_direct", "times": 1.05}]}


def results():
    out = {"arms": {}}
    for r in rows(OUT):
        a = out["arms"].setdefault(f"{r['set']}_{r['arm']}", {}); a.setdefault("acc", []).append(r["heldout_acc"]); a.setdefault("compute", []).append(r["compute"])
    return out


def table():
    rs = rows(OUT); print("setting | arm | runs | held-back accuracy mean (min..max) | whole tasks right (share) | compute M (median) | memory | firing")
    for k in SETS:
        for a in ARMS:
            q = [r for r in rs if r["set"] == k and r["arm"] == a]
            if q: acc = [r["heldout_acc"] for r in q]; print(f"{k} | {a} | {len(q)} | {st.mean(acc):.3f} ({min(acc):.2f}..{max(acc):.2f}) | {st.mean(r['heldout_exact_share'] for r in q):.2f} | {st.median(r['compute'] for r in q)/1e6:.0f} | {q[0]['memory']} | {st.mean(r['fire'] for r in q):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("table", "register", "report"): ap.add_argument(f"--{k}", action="store_true")
    A = ap.parse_args()
    if A.register:
        register(id=EID, question="Can the instruction be given both as inputs and as a gate, keeping the accuracy of inputs and part of the saving of gates?",
                 hypothesis="Inputs let a neuron add the instruction to its sum; a gate switches neurons off. Together the network can use both, so accuracy should exceed the direct gate by 5 percent, and compute should be below the input arm's because some neurons are switched off.",
                 prediction=prediction(), arms={a: a for a in ARMS}, tasks=["logic4 (144)", "number scalar (40)"], representation="as i003 and i007", seeds=SEEDS, budget=dict(min_steps=1000),
                 command="taskset -c 11 .venv/bin/python growing_networks/work/instructions/e10_both.py", script="growing_networks/work/instructions/e10_both.py", source="i003, i008")
    elif A.table: table()
    elif A.report: report(EID, prediction(), results(), "rows: growing_networks/work/instructions/e10_runs.jsonl")
    else:
        done = {(r["set"], r["arm"], r["seed"]) for r in rows(OUT)}
        for k, (mk, nho, n, H) in SETS.items():
            tasks = mk()
            for a in ARMS:
                for s in SEEDS:
                    if (k, a, s) in done: continue
                    ho, tr = inst.split(tasks, nho, s, n_train=n)
                    r, *_ = inst.run_zero_shot(a, tr, ho, s, H=H, hard_gate=True, min_steps=1000); r.update(set=k); append(OUT, r)
