"""i008-number-scalar-scale: i007 found that writing the offset of a number task as ONE signed number (offset / 3) lifts zero-shot accuracy from 0.74 to 0.95 (inputs arm).
Here: mastery of the number skill against the number of trained tasks (5, 10, 20, 30 of 40; 10 held back) with that coding, for the three arms, 10 fresh seeds (800 to 809).
Run: taskset -c 11 .venv/bin/python growing_networks/work/instructions/e8_numberscale.py [--register|--table|--report]"""
import sys, argparse, statistics as st, numpy as np
from expkit import *
import inst, e7_numbercode as e7
EID = "i008-number-scalar-scale"; OUT = HERE / "e8_runs.jsonl"; SEEDS = list(range(800, 810)); NS = [5, 10, 20, 30]; ARMS = [("direct", 8), ("key", 16), ("input", 8)]


def run(arm, k, n, seed):
    tasks = e7.recode(inst.number_family(11), "scalar"); ho, tr = inst.split(tasks, 10, seed, n_train=n)
    r, *_ = inst.run_zero_shot(arm, tr, ho, seed, H=32, k=k, hard_gate=True, min_steps=1000); return r


def prediction():
    return {"all": [{"measure": "acc_n30", "arm": "input", "is": ">", "value": 0.9}, {"measure": "acc_n30", "arm": "direct", "is": ">", "than_arm": "key", "times": 1.0},
                    {"measure": "acc_n10", "arm": "input", "is": ">", "value": 0.7}]}


def results():
    out = {"arms": {}}
    for r in rows(OUT): out["arms"].setdefault(r["arm"], {}).setdefault(f"acc_n{r['n_train']}", []).append(r["heldout_acc"])
    return out


def table():
    rs = rows(OUT); print("arm | trained tasks (of 40) | runs | held-back accuracy mean (min..max) | whole tasks right of 10 | copy-nearest-instruction | compute M | memory | firing")
    for a, k in ARMS:
        for n in NS:
            q = [r for r in rs if r["arm"] == a and r["n_train"] == n]
            if q: acc = [r["heldout_acc"] for r in q]; print(f"{a} | {n} | {len(q)} | {st.mean(acc):.3f} ({min(acc):.2f}..{max(acc):.2f}) | {st.mean(r['heldout_exact'] for r in q):.1f} | {st.mean(r['nn'] for r in q):.2f} | {st.median(r['compute'] for r in q)/1e6:.0f} | {q[0]['memory']} | {st.mean(r['fire'] for r in q):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("table", "register", "report"): ap.add_argument(f"--{k}", action="store_true")
    A = ap.parse_args()
    if A.register:
        register(id=EID, question="With the offset written as one signed number, how does mastery of the number skill grow with the number of trained tasks, in each arm?",
                 hypothesis="The single-number offset (i007) makes unseen offsets easy to interpolate, so inputs reach 0.9 or more with 30 trained tasks and 0.7 or more with 10; gates (direct, key) stay below inputs because a gate can only turn nodes on, off or over.",
                 prediction=prediction(), arms={a: f"{a} gate/arm" for a, _ in ARMS}, tasks=[t.name for t in inst.number_family(11)], representation="offset coded as one number t/3; relation one-hot; flip +-1", seeds=SEEDS,
                 budget=dict(H=32, min_steps=1000, n_train=NS, n_hold=10), command="taskset -c 11 .venv/bin/python growing_networks/work/instructions/e8_numberscale.py", script="growing_networks/work/instructions/e8_numberscale.py", source="i007")
    elif A.table: table()
    elif A.report: report(EID, prediction(), results(), "rows: growing_networks/work/instructions/e8_runs.jsonl")
    else:
        done = {(r["arm"], r["n_train"], r["seed"]) for r in rows(OUT)}
        for n in NS:
            for a, k in ARMS:
                for s in SEEDS:
                    if (a, n, s) not in done: append(OUT, run(a, k, n, s))
