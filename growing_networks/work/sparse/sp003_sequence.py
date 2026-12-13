"""sp003: teach the tasks one after another on the sparse arm (ReLU + hard gate + activity penalty, fixed size 48).

Order: the 22 logic tasks of skills 0 and 1 mixed at random, then the 10 arithmetic tasks of skill 2. After each new task is added, the
network trains on ALL tasks taught so far plus the new one (rehearsal of everything; stop when every one of them is right on every
question, at most 3000 steps), then that moment's firing regions are read:
  - a task's region = hidden neurons that fire on at least a quarter of its questions ("core").
  - for a new task of a skill that already has earlier tasks: mean overlap (Jaccard) of its region with earlier tasks of the SAME skill
    against earlier tasks of the OTHER skill; and the share of its region lying inside the union of the same-skill regions.
  - for a new skill (arithmetic): the share of its region on neurons no earlier task's region used, against the share of such unused
    neurons in the whole network (chance); ratio above 1 = prefers unused neurons.
No speed claim is made (no shuffled-answers control was run), so steps per task are reported only as a cost.

    taskset -c 1 .venv/bin/python growing_networks/work/sparse/sp003_sequence.py [--dry]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from splib import *  # noqa: E402,F401,F403
HERE = Path(__file__).resolve().parent

EXP = "sp003-teach-in-sequence"
SEEDS = list(range(6200, 6210))
H = 48
ARM = "e_relu_gate_pen"
KW = {"lam": 0.01, "lam_g": 0.003}


def regions(net):
    f = net.forward()
    fire = net.fires(f)
    return fire.mean(1) >= 0.25


def jac(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def one(seed):
    Y, skill = make_tasks("struct", seed)
    rng = np.random.default_rng(seed)
    K = Y.shape[1]
    first = [t for t in range(K) if skill[t] != 2]
    second = [t for t in range(K) if skill[t] == 2]
    order = list(rng.permutation(first)) + list(rng.permutation(second))
    net = Shared(6, K, H, ARM, seed, **KW)
    learned = []
    ch = 0.0
    steps_tot = 0
    same_o, diff_o, inside_same, inside_other, inside_new = [], [], [], [], []
    unused_share, chance = [], []
    fails = 0
    for n in order:
        n = int(n)
        learned.append(n)
        r = net.train(Y, max_steps=3000, tasks=np.array(learned))
        ch += r["charged"]
        steps_tot += r["steps"]
        if not r["done"]:
            fails += 1
        R = regions(net)
        prev = [u for u in learned if u != n]
        if len(prev) == 0 or R[n].sum() == 0:
            continue
        same = [u for u in prev if skill[u] == skill[n]]
        other = [u for u in prev if skill[u] != skill[n]]
        if skill[n] != 2 and same and other:
            same_o.append(np.nanmean([jac(R[n], R[u]) for u in same]))
            diff_o.append(np.nanmean([jac(R[n], R[u]) for u in other]))
            us = np.any(R[same], axis=0)
            uo = np.any(R[other], axis=0)
            inside_same.append(float((R[n] & us).sum() / R[n].sum()))
            inside_other.append(float((R[n] & uo & ~us).sum() / R[n].sum()))
            inside_new.append(float((R[n] & ~us & ~uo).sum() / R[n].sum()))
        if skill[n] == 2 and prev:
            used = np.any(R[prev], axis=0)
            unused_share.append(float((R[n] & ~used).sum() / R[n].sum()))
            chance.append(float((~used).mean()))
    acc = net.accuracy_all(Y)
    f = net.forward()
    return dict(all_kept=int((acc == 1).all()), kept=int((acc == 1).sum()), failed_stages=fails, steps=steps_tot, train_charged=ch,
                overlap_same=float(np.mean(same_o)) if same_o else None, overlap_other=float(np.mean(diff_o)) if diff_o else None,
                overlap_gap=float(np.mean(same_o) - np.mean(diff_o)) if same_o else None,
                inside_same=float(np.mean(inside_same)) if same_o else None, inside_other_only=float(np.mean(inside_other)) if same_o else None,
                inside_new=float(np.mean(inside_new)) if same_o else None,
                newskill_unused_share=float(np.mean(unused_share)) if unused_share else None,
                newskill_unused_chance=float(np.mean(chance)) if chance else None,
                newskill_unused_ratio=float(np.mean(unused_share) / max(np.mean(chance), 1e-9)) if unused_share and np.mean(chance) > 0 else None,
                final_share_per_question=net.firing_report(skill)["share_per_question"])


def prediction():
    return {"all": [
        {"measure": "all_kept", "arm": "sequence", "is": ">=", "value": 1},
        {"measure": "overlap_gap", "arm": "sequence", "is": ">", "value": 0.0},
        {"measure": "inside_same", "arm": "sequence", "is": ">", "value": 0.5},
        {"measure": "newskill_unused_ratio", "arm": "sequence", "is": "<=", "value": 1.2},
    ]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    from swarm import protocol
    reg = not a.dry
    if reg and EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="sparse",
            question="Taught one after another on the sparse arm, does a new task of a known skill reuse that skill's region, and does a "
                     "new skill take neurons that earlier tasks left unused?",
            hypothesis="A new logic task on inputs a (or b) lands mostly inside the region of earlier tasks on the same inputs, with more "
                       "overlap than with the other skill's tasks. The arithmetic skill reads both inputs and the earlier regions already "
                       "cover most of a 48-neuron network, so it does NOT prefer unused neurons (ratio to chance at most 1.2).",
            prediction=prediction(), arms={"sequence": "ReLU + gate + penalty, 48 hidden neurons, rehearsal of all tasks so far"},
            tasks=["struct: skill 0 and 1 mixed, then skill 2"], representation="signed inputs, cross-entropy, Adam",
            seeds=SEEDS, budget={"max_steps_per_stage": 3000},
            command="taskset -c 1 .venv/bin/python growing_networks/work/sparse/sp003_sequence.py",
            script="growing_networks/work/sparse/sp003_sequence.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"])))
    rows = []
    for s in SEEDS:
        t = time.time()
        r = one(s)
        r["seed"] = s
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, "%.0fs" % (time.time() - t), flush=True)
    res = {"arms": {"sequence": {}}}
    for r in rows:
        for k, v in r.items():
            res["arms"]["sequence"].setdefault(k, []).append(v)
    (HERE / "sp003_rows.json").write_text(json.dumps(rows, default=float))
    med = lambda k: float(np.median([x for x in res["arms"]["sequence"][k] if x is not None]))  # noqa: E731
    print("\nmedians:", {k: round(med(k), 3) for k in res["arms"]["sequence"] if k != "seed"})
    if not reg:
        print(json.dumps(protocol.judge(prediction(), res)))
    else:
        e = protocol.report(EXP, res, agent="sparse")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
