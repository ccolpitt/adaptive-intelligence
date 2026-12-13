"""r005: taught one after another. Stage A: the 16 residue tasks (skills prod and sum). Stage B: the 8 parity tasks, trained alone
(no lessons on old tasks). Then: how many old tasks are still right, and what do lessons cost to bring the slipped ones back?
Arms (H = 128):
  open        every gate open throughout (control)
  gated       stage A gates closed by prune-and-retrain; stage B tasks start with every gate open and are pruned too
  gated_frz   as gated, but in stage B the shared weights into any neuron that an old task has open are frozen (new tasks may still
              use those neurons, read-only)
Lessons: train old tasks that slipped together with the new ones until every task is right (up to 3000 steps), charged."""
import sys, json, time
import numpy as np
import torch
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
from rnet import RNet, fit, prune
from tasks2 import make_tasks2
from swarm import protocol

EID = "r005-sequence-with-gates"
SEEDS = [0, 1, 2]
H = 128
ARMS = ["open", "gated", "gated_frz"]


def run(arm, Y, seed):
    old = list(range(16)); new = list(range(16, 24))
    net = RNet(24, H, seed)
    comp = 0.0
    o = fit(net, Y, tasks=old); comp += o["compute"]
    if arm != "open":
        comp += prune(net, Y, tasks=old)
    a_ok = int(net.ok(Y)[old].sum())
    a_open = float(net.M[old].sum(1).float().mean())
    colf = net.M[old].any(0) if arm == "gated_frz" else None
    o = fit(net, Y, tasks=new, col_frozen=colf); comp_b = o["compute"]
    if arm != "open":
        comp_b += prune(net, Y, tasks=new, col_frozen=colf)
    okv = net.ok(Y)
    old_kept = int(okv[old].sum()); new_kept = int(okv[new].sum())
    slipped = [t for t in old if not bool(okv[t])]
    lesson = 0.0; lesson_ok = True
    if slipped:
        o = fit(net, Y, tasks=slipped + new, max_steps=3000, col_frozen=None); lesson = o["compute"]; lesson_ok = o["done"]
    okv = net.ok(Y)
    return dict(stageA_kept=a_ok, stageA_open=a_open, old_kept_after_B=old_kept, new_kept=new_kept, new_open=float(net.M[new].sum(1).float().mean()),
                lesson_compute=lesson, all_right_after_lessons=int(okv.sum()), stageB_compute=comp_b, total_compute=comp + comp_b + lesson,
                frozen_cols=int(colf.sum()) if colf is not None else 0)


def main():
    dry = "--dry" in sys.argv
    pred = {"all": [
        {"measure": "old_kept_after_B", "arm": "gated", "is": ">", "than_arm": "open", "times": 1.0},
        {"measure": "old_kept_after_B", "arm": "gated_frz", "is": ">=", "value": 16, "stat": "min"},
        {"measure": "new_kept", "arm": "gated_frz", "is": ">=", "value": 8, "stat": "min"},
        {"measure": "lesson_compute", "arm": "gated", "is": "<", "than_arm": "open", "times": 1.0}]}
    if not dry:
        protocol.register(dict(id=EID, agent="router",
            question="When the parity skill is taught after the residue skills with no lessons on old tasks, do closed gates leave more old tasks right than open gates, and does freezing the weights into old tasks' open neurons keep them all at no cost to the new skill?",
            hypothesis="With gates closed, a new task changes the shared weights of fewer neurons that old tasks use, so more old tasks survive and lessons cost less than with every gate open; freezing those neurons' weights keeps all 16 by construction, and the new tasks still fit in the free and read-only neurons.",
            prediction=pred, arms={a: a for a in ARMS}, tasks=["16 residue tasks, then 8 parity tasks"], representation="8 input bits +-1",
            seeds=SEEDS, budget={"H": H, "max_steps": 6000, "lesson_steps": 3000},
            command="taskset -c 2 .venv/bin/python growing_networks/work/router/r005_sequence.py", script="growing_networks/work/router/r005_sequence.py",
            follows=["r002-gates-that-close", "sp003"], components=protocol.component_versions([])))
    T = make_tasks2()
    keys = ["stageA_kept", "stageA_open", "old_kept_after_B", "new_kept", "new_open", "lesson_compute", "all_right_after_lessons", "stageB_compute", "total_compute", "frozen_cols"]
    res = {"arms": {a: {k: [] for k in keys} for a in ARMS}}
    rows = []
    for s in SEEDS:
        for a in ARMS:
            t0 = time.time()
            r = run(a, T["Y"], 4000 + s)
            for k in keys:
                res["arms"][a][k].append(r[k])
            rows.append(dict(seed=s, arm=a, secs=time.time() - t0, **r))
            print(s, a, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True)
            json.dump(rows, open(HERE / "r005_rows.json", "w"))
    j = protocol.judge(pred, res)
    print(j["verdict"], json.dumps(j["parts"]))
    if not dry:
        protocol.report(EID, res, notes="Rows in growing_networks/work/router/r005_rows.json.")


main()
