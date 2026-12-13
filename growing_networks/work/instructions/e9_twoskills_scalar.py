"""i009-two-skills-scalar: i005 again (logic and number relations on one network, one shared yes/no output) with the offset of number tasks written as one signed number (i007).
Instruction = 13 nodes: 7 logic nodes (zeros for number tasks), then 6 number nodes (relation one-hot 4, offset / 3, flip; zeros for logic tasks). 6 logic and 10 number combinations held back.
Run: taskset -c 11 .venv/bin/python growing_networks/work/instructions/e9_twoskills_scalar.py [--register|--table|--report]"""
import sys, argparse, statistics as st, numpy as np, torch
from expkit import *
import inst, e5_twoskills as e5, e7_numbercode as e7
EID = "i009-two-skills-scalar"; OUT = HERE / "e9_runs.jsonl"; SEEDS = list(range(900, 910)); H = 48; ARMS = e5.ARMS


def families():
    lg = inst.logic_family(inst.BASES3, 3, False, 13)
    nm = [inst.Task(t.name, t.skill, [0.0] * 7 + list(t.code), t.X, t.y, t.meta) for t in e7.recode(inst.number_family(11), "scalar")]
    return lg, nm


def run(arm, k, seed):
    lg, nm = families(); hl, tl = inst.split(lg, 6, seed); hn, tn = inst.split(nm, 10, seed); tr, ho = tl + tn, hl + hn; order = tr + ho
    net = inst.Net(arm, [t.code for t in order], seed, H=H, k=k, hard_gate=True)
    X, Y, tid, w = inst.pack(tr); r = inst.train(net, X, Y, tid, w, len(order), steps=2000, min_steps=1000)
    per = inst.evaluate(net, list(range(len(tr), len(order))), ho)
    row = dict(arm=arm, seed=seed, train_learned=int((r["acc"][:len(tr)] == 1).sum()), n_train=len(tr), compute=r["compute"], memory=net.n_params(),
               logic_acc=float(per[:6].mean()), number_acc=float(per[6:].mean()), logic_exact=int((per[:6] == 1).sum()), number_exact=int((per[6:] == 1).sum()))
    if arm != "input": row.update(e5.groups(net, order, np.random.default_rng(seed)))
    return row


def prediction():
    return {"all": [{"measure": "number_acc", "arm": "input", "is": ">", "value": 0.9}, {"measure": "logic_acc", "arm": "input", "is": ">", "value": 0.85},
                    {"measure": "number_acc", "arm": "input", "is": ">", "than_arm": "direct", "times": 1.0}]}


def results():
    out = {"arms": {}}
    for r in rows(OUT):
        a = out["arms"].setdefault(r["arm"], {})
        for k in ("logic_acc", "number_acc"): a.setdefault(k, []).append(r[k])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("table", "register", "report"): ap.add_argument(f"--{k}", action="store_true")
    A = ap.parse_args()
    if A.register:
        register(id=EID, question="With the single-number offset coding, are both skills mastered on held-back combinations on one network and one shared output?",
                 hypothesis="The two skills read different question nodes, and the better number coding should lift the number skill from 0.63 to near 0.9 in the inputs arm without hurting logic.",
                 prediction=prediction(), arms={a: a for a, _ in ARMS}, tasks=[t.name for t in sum(families(), [])], representation="10 question nodes; 13 instruction nodes (offset as one number)", seeds=SEEDS,
                 budget=dict(H=H, min_steps=1000, n_hold=16), command="taskset -c 11 .venv/bin/python growing_networks/work/instructions/e9_twoskills_scalar.py", script="growing_networks/work/instructions/e9_twoskills_scalar.py", source="i005, i007")
    elif A.table:
        e5.OUT = OUT; e5.table()
    elif A.report: report(EID, prediction(), results(), "rows: growing_networks/work/instructions/e9_runs.jsonl")
    else:
        done = {(r["arm"], r["seed"]) for r in rows(OUT)}
        for a, k in ARMS:
            for s in SEEDS:
                if (a, s) not in done: append(OUT, run(a, k, s))
