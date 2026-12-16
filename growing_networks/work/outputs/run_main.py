"""20261216 outputs: experiments o1, o2, o3 (one set of runs, three registered predictions).

    OMP_NUM_THREADS=1 taskset -c 8 .venv/bin/python -W ignore growing_networks/work/outputs/run_main.py            # register, run, report
    OMP_NUM_THREADS=1 taskset -c 8 .venv/bin/python -W ignore growing_networks/work/outputs/run_main.py --dry --seeds 12710,12711,12712
        (--dry registers nothing, reports nothing, writes only results/dry_<seeds>.json; about 4 minutes for 3 seeds)

o1  Does a network that chooses its own output channel learn the same tasks as one whose channel the program fixes?
o2  When a number and fingers are both acceptable, which does it choose, and which is learned in fewer exposures / held-back better?
o3  For tasks it was never taught, does it choose an acceptable kind of output from the instruction alone?
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import chan  # noqa: E402
from swarm import protocol  # noqa: E402

ROUNDS = 600
SEEDS = [12700, 12701, 12702, 12703, 12704, 12705]
ARMS = {"chosen": ("chosen", "number"), "fixed_number": ("fixed", "number"), "fixed_fingers": ("fixed", "fingers")}
DUAL = [n for n in chan.TRAIN if chan.TASKS[n]["accept"] == {"number", "fingers"}]


def med(xs):
    xs = [math.inf if x is None else x for x in xs]
    m = float(np.median(xs))
    return None if math.isinf(m) else m


def summarise(r):
    lr = r["learned_round"]
    fin = r["final"]
    acc_share = []   # share of all questions (train and held-back) answered on an acceptable channel
    for n, v in fin.items():
        for part in ("train", "hold"):
            if v[part] is None:
                continue
            ch = v[part]["channels"]
            acc_share.append(sum(c for i, c in enumerate(ch) if chan.CH[i] in chan.TASKS[n]["accept"]) / sum(ch))
    dual_ch = np.zeros(4)
    hold_acc = []
    for n in DUAL:
        for part in ("train", "hold"):
            if fin[n][part] is not None:
                dual_ch += np.array(fin[n][part]["channels"])
        if fin[n]["hold"] is not None:
            hold_acc.append(fin[n]["hold"]["acc"])
    ho = r["heldout_tasks"]
    ho_acc_share, ho_val = [], []
    for n, v in ho.items():
        ch = v["train"]["channels"]
        ho_acc_share.append(sum(c for i, c in enumerate(ch) if chan.CH[i] in chan.TASKS[n]["accept"]) / sum(ch))
        ho_val.append(v["train"]["acc"])
    return {
        "tasks_learned": sum(v is not None for v in lr.values()),
        "median_rounds": med(list(lr.values())),
        "acceptable_share": float(np.mean(acc_share)),
        "dual_median_rounds": med([lr[n] for n in DUAL]),
        "dual_hold_acc": float(np.mean(hold_acc)),
        "dual_number_share": float(dual_ch[0] / dual_ch.sum()),
        "dual_fingers_share": float(dual_ch[1] / dual_ch.sum()),
        "heldout_acceptable_share": float(np.mean(ho_acc_share)),
        "heldout_value_acc": float(np.mean(ho_val)),
        "compute": r["compute"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    if not args.dry and (HERE / "results" / "main.json").exists():
        sys.exit("results/main.json already exists; results are written once")

    P = [
        # o1
        {"measure": "acceptable_share", "arm": "chosen", "is": ">=", "value": 0.9},
        {"measure": "tasks_learned", "arm": "chosen", "is": ">=", "value": 9},
        {"measure": "tasks_learned", "arm": "fixed_number", "is": ">=", "value": 10},
        {"measure": "median_rounds", "arm": "chosen", "is": ">", "than_arm": "fixed_number", "times": 1.0},
    ]
    P2 = [
        {"measure": "dual_number_share", "arm": "chosen", "is": ">=", "value": 0.5},
        {"measure": "dual_median_rounds", "arm": "fixed_fingers", "is": ">", "than_arm": "fixed_number", "times": 1.0},
        {"measure": "dual_hold_acc", "arm": "fixed_fingers", "is": "<=", "than_arm": "fixed_number", "times": 1.0},
    ]
    P3 = [
        {"measure": "heldout_acceptable_share", "arm": "chosen", "is": ">=", "value": 0.9},
        {"measure": "heldout_value_acc", "arm": "chosen", "is": "<=", "value": 0.5},
    ]
    common = dict(
        agent="outputs", tasks=chan.TRAIN + ["(held out) " + h for h in chan.HELD_OUT],
        representation="question numbers divided by 7 plus a bag of words of the written instruction; "
                       "outputs: number, 10 fingers, yes-or-no, left-right action, four 'answering here' neurons",
        seeds=seeds,
        budget={"rounds": ROUNDS, "steps_per_round": 4, "learning_rate": 0.003, "hidden": "2 x 128 tanh",
                "round": "one showing of every training question"},
        command="OMP_NUM_THREADS=1 taskset -c 8 .venv/bin/python -W ignore growing_networks/work/outputs/run_main.py",
        script="growing_networks/work/outputs/run_main.py",
        components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
        source="Owner's goal of 15 December 2026 (the network chooses how it answers). Tuning: one pilot run, seed 12799 "
               "(outside the registered seeds), 200 rounds, to debug the code; the round budget was then raised to 600 "
               "because parity3 and majority3 were not learned by round 200.",
    )
    ARMTXT = {"chosen": "network picks its channel; evaluator gives reward for the picked channel and the truth in that form if it can carry it",
              "fixed_number": "CONTROL, breaks the rule of no outside hands: the program assigns the channel by the task; both-acceptable tasks use number",
              "fixed_fingers": "CONTROL, same, but both-acceptable tasks use fingers"}
    if not args.dry:
        protocol.register(dict(
            id="o1-choose-own-channel", question="Can a network learn 11 tasks while choosing its own output channel, and what does that cost?",
            hypothesis="Reward for the evaluator's verdict alone is enough for the network to find an acceptable channel for each task, "
                       "but each question trains only the channel the network happened to pick, so the choosing network needs more exposures than a network whose channel the program fixes.",
            prediction={"all": P}, arms=ARMTXT, **common))
        protocol.register(dict(
            id="o2-number-or-fingers", question="When both number and fingers are acceptable, which does the network choose, and which is learned faster and generalises better?",
            hypothesis="One number neuron is easier to learn and generalises better than ten finger neurons, so the network will mostly choose the number neuron.",
            prediction={"all": P2}, arms=ARMTXT, **common))
        protocol.register(dict(
            id="o3-untaught-tasks", question="For tasks never taught, does the network choose an acceptable kind of output from the instruction alone, and give the right value?",
            hypothesis="Words shared with taught instructions ('Is', 'What is', 'push left or right') carry the answer's kind, so the channel will be acceptable, "
                       "but the value cannot be right without learning the rule (go_away is the opposite of the taught go_to_target).",
            prediction={"all": P3}, arms=ARMTXT, **common))
    results = {"arms": {a: {} for a in ARMS}}
    raw = {}
    t0 = time.time()
    for a, (arm, fd) in ARMS.items():
        for s in seeds:
            r = chan.train_run(s, arm, rounds=ROUNDS, fixed_dual=fd)
            r.pop("net", None); raw[f"{a}:{s}"] = r
            for k, v in summarise(r).items():
                results["arms"][a].setdefault(k, []).append(v)
            print(f"{a} seed {s} done {time.time() - t0:.0f}s learned={summarise(r)['tasks_learned']}/11", flush=True)
    outdir = HERE / "results"
    outdir.mkdir(exist_ok=True)
    tag = "main" if not args.dry else "dry_" + "_".join(map(str, seeds))
    (outdir / f"{tag}.json").write_text(json.dumps({"summary": results, "raw": raw}, default=str, indent=1))
    for pid, pr in (("o1-choose-own-channel", P), ("o2-number-or-fingers", P2), ("o3-untaught-tasks", P3)):
        print(pid, protocol.judge({"all": pr}, results)["verdict"])
    if not args.dry:
        for pid, pr in (("o1-choose-own-channel", P), ("o2-number-or-fingers", P2), ("o3-untaught-tasks", P3)):
            protocol.report(pid, results, notes="Full per-seed output in growing_networks/work/outputs/results/main.json")


if __name__ == "__main__":
    main()
