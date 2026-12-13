"""i007-instruction-coding-numbers: the number skill (40 tasks: relation, offset, flip) was the weakest in i003 (0.58 to 0.75 on never-trained tasks with 30 trained).
Does HOW the instruction is written change that? Same 30 trained / 10 held-back split per seed, same network (H = 32), arms direct gate and instruction-as-inputs.
Codings of the offset t (-3..3) in the 11-node (or other width) instruction:
  therm   6 nodes, +1 when t >= -2, -1, 0, 1, 2, 3 (as i003)
  onehot  7 nodes, one per offset (no order is given)
  scalar  1 node, t / 3 (order and size given as one number)
Extra regime: 'long3000' = at least 3000 steps (named change; work is reported).
Run: taskset -c 11 .venv/bin/python growing_networks/work/instructions/e7_numbercode.py [--register|--table|--report]"""
import sys, argparse, statistics as st, numpy as np
from expkit import *
import inst
EID = "i007-instruction-coding-numbers"; OUT = HERE / "e7_runs.jsonl"; SEEDS = list(range(700, 710))
CONFIGS = [(c, a, ms) for c in ("therm", "onehot", "scalar") for a in ("direct", "input") for ms in (1000,)] + [("therm", "direct", 3000), ("therm", "input", 3000)]
RELS = ["eq", "lt", "near", "sum"]


def recode(tasks, coding):
    out = []
    for t in tasks:
        r = [1.0 if t.meta["base"] == x else -1.0 for x in RELS]; off = t.meta["off"]; flip = t.code[-1]
        if coding == "therm": o = [1.0 if off >= j else -1.0 for j in range(-2, 4)]
        elif coding == "onehot": o = [1.0 if off == j else -1.0 for j in range(-3, 4)]
        else: o = [off / 3.0]
        u = inst.Task(t.name, t.skill, r + o + [flip], t.X, t.y, t.meta); out.append(u)
    return out


def run(coding, arm, ms, seed):
    tasks = recode(inst.number_family(11), coding); ho, tr = inst.split(tasks, 10, seed, n_train=30)
    r, *_ = inst.run_zero_shot(arm, tr, ho, seed, H=32, hard_gate=True, min_steps=ms); r.update(coding=coding, min_steps=ms); return r


def prediction():
    return {"all": [{"measure": "heldout_acc", "arm": "scalar_direct_1000", "is": ">", "than_arm": "therm_direct_1000", "times": 1.1},
                    {"measure": "heldout_acc", "arm": "therm_input_3000", "is": ">", "than_arm": "therm_input_1000", "times": 1.0}]}


def results():
    out = {"arms": {}}
    for r in rows(OUT): out["arms"].setdefault(f"{r['coding']}_{r['arm']}_{r['min_steps']}", {}).setdefault("heldout_acc", []).append(r["heldout_acc"])
    return out


def table():
    rs = rows(OUT); print("coding | arm | min steps | runs | held-back accuracy mean (min..max) | whole tasks right of 10 | compute M (median) | memory")
    for c, a, ms in CONFIGS:
        q = [r for r in rs if (r["coding"], r["arm"], r["min_steps"]) == (c, a, ms)]
        if q: acc = [r["heldout_acc"] for r in q]; print(f"{c} | {a} | {ms} | {len(q)} | {st.mean(acc):.3f} ({min(acc):.2f}..{max(acc):.2f}) | {st.mean(r['heldout_exact'] for r in q):.2f} | {st.median(r['compute'] for r in q)/1e6:.0f} | {q[0]['memory']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("table", "register", "report"): ap.add_argument(f"--{k}", action="store_true")
    A = ap.parse_args()
    if A.register:
        register(id=EID, question="Does the way the offset is written in the instruction (ordered thermometer, one-hot, single number) change zero-shot mastery of the number skill?",
                 hypothesis="Mastery of unseen offsets needs the instruction to say which offsets are near each other. A single signed number carries order and size and should beat the 6-node thermometer by 10 percent; one-hot carries no order and should be worst. More steps (3000) should raise the input arm.",
                 prediction=prediction(), arms={f"{c}_{a}_{m}": f"offset coding {c}, arm {a}, at least {m} steps" for c, a, m in CONFIGS}, tasks=[t.name for t in inst.number_family(11)],
                 representation="two numbers 0..3 as 3-node thermometers; instruction codings as listed; one shared output", seeds=SEEDS, budget=dict(H=32, n_train=30, n_hold=10),
                 command="taskset -c 11 .venv/bin/python growing_networks/work/instructions/e7_numbercode.py", script="growing_networks/work/instructions/e7_numbercode.py", source="i003")
    elif A.table: table()
    elif A.report: report(EID, prediction(), results(), "rows: growing_networks/work/instructions/e7_runs.jsonl")
    else:
        done = {(r["coding"], r["arm"], r["min_steps"], r["seed"]) for r in rows(OUT)}
        for c, a, ms in CONFIGS:
            for s in SEEDS:
                if (c, a, ms, s) not in done: append(OUT, run(c, a, ms, s))
