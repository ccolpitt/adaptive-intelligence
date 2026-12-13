"""r002: which way of closing gates leaves fewest open per task, with all 24 tasks right? Tuning seeds 0..2, sizes 32/64/128."""
import sys, json, time
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
from rnet import *
from tasks2 import make_tasks2
from swarm import protocol

EID = "r002-gates-that-close"
SEEDS = [0, 1, 2]
SIZES = {"open": [32, 64], "pen": [64, 128], "prune": [64, 128, 256]}
ARMS = {"open": dict(name="open"), "pen": dict(name="pen", lam=0.01), "prune": dict(name="prune")}
SEP_PQ = 62.0          # r001: separate networks, multiplications per question (median over 3 seeds: 62.1, 61.4, 62.1)


def main():
    dry = "--dry" in sys.argv
    arms = [f"{a}_{H}" for a in ARMS for H in SIZES[a]]
    pred = {"all": [
        {"measure": "kept", "arm": "prune_64", "is": ">=", "value": 24, "stat": "min"},
        {"measure": "open_share", "arm": "prune_64", "is": "<=", "value": 0.3},
        {"measure": "open_share", "arm": "prune_128", "is": "<=", "value": 0.12},
        {"measure": "open_share", "arm": "prune_64", "is": "<", "than_arm": "pen_64", "times": 0.6},
        {"measure": "ov_ratio", "arm": "prune_128", "is": ">=", "value": 2.0},
        {"measure": "per_question", "arm": "prune_128", "is": "<", "value": 2.0 * SEP_PQ}]}
    if not dry:
        protocol.register(dict(id=EID, agent="router",
            question="On one shared network (shared hidden weights, per-task hidden bias, per-task outgoing weights, a hard 0/1 gate per task and neuron) learning all 24 tasks of the round-seven set, how far can the gates be closed with every task still right, by a soft L1 cost then hardening, or by prune-and-retrain?",
            hypothesis="Prune-and-retrain closes most gates (at most 30% open at 64 neurons) because it tests each closure against the task, while an L1 cost on outgoing weights leaves many small-but-needed weights open. Per question it still stays above separate networks but within 2 times at 128 neurons, and the gates open for tasks of one skill overlap at least twice as much as those of different skills.",
            prediction=pred,
            arms={"open_H": "every gate open (control), H hidden", "pen_H": "train open; then 1500 steps with L1 cost 0.01 on outgoing weights of tasks already right; close gates with mean |contribution| < 5% of the task's largest; fine-tune",
                  "prune_H": "train open; then rounds: close the 20% least important open gates of every task, fine-tune up to 1500 steps, reopen for tasks still wrong (they are then left alone), halve the share on a failed round"},
            tasks=["prod_mod*", "sum_mod*", "par_*"], representation="8 input bits +-1; answer sign; 256 questions", seeds=SEEDS,
            budget={"max_steps": 6000, "lr": 0.03, "sizes": SIZES},
            command="taskset -c 2 .venv/bin/python growing_networks/work/router/r002_close.py", script="growing_networks/work/router/r002_close.py",
            follows=["r001-separate-larger-tasks", "sp001"], components=protocol.component_versions([])))
    T = make_tasks2()
    keys = ["kept", "open_share", "open_mean", "per_question", "train_compute", "ov_same", "ov_diff", "ov_ratio", "pq_ratio", "secs"]
    res = {"arms": {a: {k: [] for k in keys} for a in arms}}
    rows = []
    for s in SEEDS:
        for a, cfg in ARMS.items():
            for H in SIZES[a]:
                t0 = time.time()
                net, r = method(cfg["name"], T["Y"], T["skill"], H, 1000 * s + H, lam=cfg.get("lam", 0.0))
                r["secs"] = time.time() - t0
                r["ov_ratio"] = r["ov_same"] / max(r["ov_diff"], 1e-9)
                r["pq_ratio"] = r["per_question"] / SEP_PQ
                for k in keys:
                    res["arms"][f"{a}_{H}"][k].append(r[k])
                rows.append(dict(seed=s, arm=f"{a}_{H}", **r, open_per_task=net.M.sum(1).tolist()))
                print(s, a, H, json.dumps({k: round(r[k], 3) for k in keys}), flush=True)
                json.dump(rows, open(HERE / "r002_rows.json", "w"))
    j = protocol.judge(pred, res)
    print(j["verdict"], json.dumps(j["parts"]))
    if not dry:
        protocol.report(EID, res, notes="Rows with per-task open counts in growing_networks/work/router/r002_rows.json.")


main()
