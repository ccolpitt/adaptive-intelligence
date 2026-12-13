"""cmb003: when the network is full, grow only when mixed lessons have failed; up to 64 tasks; then re-teach and prune.

    taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb003_grow.py [--dry]

Learner: shared answer neuron, signed gate, open weights, mixed lessons (as cmb001's shared_mixed), no size limit,
starting from ONE hidden node.
  grow_fail   a node is added only after 300 steps of mixed lessons on the same task have not made every question
              of the new task and the tested old tasks right ('lessons tried and failed')
  grow_stall  (comparison) round three's rule: a node is added when the count of wrong questions in the step's batch
              has not reached a new low for 50 steps
Then, for grow_fail, 'reteach': all tasks are taught together until all are right (nothing to do if they already
are), and nodes that no task needs are removed (least ablation effect first, kept only if no task loses an answer).
Reported: tasks kept, hidden nodes, nodes ever added, tasks that needed at least one added node, compute, memory.
Tuning of 'fail_steps' (300 or 600) on seed 100 only.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import cmb  # noqa: E402

EXP = "cmb003-grow-only-when-lessons-fail"
SEEDS = list(range(700, 710))
FAMS = ["random", "related"]
NS = [16, 32, 64]
ROWS = HERE / "cmb003_rows.jsonl"
ARMS = ["grow_fail", "grow_stall", "grow_fail_reteach", "together"]


def one(f, n, s):
    rows = []
    tog = cmb.run("together", f, n, s)
    rows.append(dict(arm="together", family=f, n=n, seed=s, kept=tog["kept"], hidden=tog["hidden"],
                     compute=tog["compute"], memory=tog["memory"], added=tog["grown"], grew_tasks=0))
    r = cmb.run("shared_mixed", f, n, s, P={"grow": "fail", "fail_steps": 300})
    rows.append(dict(arm="grow_fail", family=f, n=n, seed=s, kept=r["kept"], hidden=r["hidden"], compute=r["compute"],
                     memory=r["memory"], added=r["grown"], grew_tasks=r["grew_tasks"], fails=r["fails"]))
    # re-teach together, then remove nodes nothing needs, on the same network
    net, Y, led = r["net"], r["Y"], r["net"].led
    c0 = led.compute
    net.reset_adam()
    cmb.joint_phase(net, Y, range(n), {}, 6000)
    cmb.prune(net, Y, range(n))
    kept = int((net.correct(Y, range(n)) == cmb.NQ).sum())
    rows.append(dict(arm="grow_fail_reteach", family=f, n=n, seed=s, kept=kept, hidden=net.H, compute=led.compute,
                     memory=led.peak_mem, added=r["grown"], grew_tasks=r["grew_tasks"], extra_compute=led.compute - c0))
    r = cmb.run("shared_mixed", f, n, s, P={"grow": "stall"})
    rows.append(dict(arm="grow_stall", family=f, n=n, seed=s, kept=r["kept"], hidden=r["hidden"], compute=r["compute"],
                     memory=r["memory"], added=r["grown"], grew_tasks=r["grew_tasks"], fails=r["fails"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        *[{"measure": f"kept:{f}:{n}", "arm": "grow_fail", "is": ">=", "value": n} for f in FAMS for n in NS],
        *[{"measure": f"hidden:{f}:{n}", "arm": "grow_fail", "is": "<", "than_arm": "grow_stall"} for f in FAMS for n in (32, 64)],
        *[{"measure": f"hidden:{f}:64", "arm": "grow_fail_reteach", "is": "<", "than_arm": "grow_fail"} for f in FAMS],
    ]}
    from swarm import protocol
    if not a.dry and EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="combine",
            question="If a node is added only after mixed lessons have failed on a new task, how often is that needed up to "
                     "64 tasks, how large does the network get, and does re-teaching all tasks then remove nodes?",
            hypothesis="Round four found that growing at the first stall adds nodes that lessons could have made unnecessary. "
                       "Growing only after lessons fail should keep every task up to 64 tasks, end smaller than growing at "
                       "the first stall (32 and 64 tasks), and re-teaching together then pruning should shrink it further. "
                       "Refuted if any of these fail at the median.",
            prediction=pred,
            arms={"grow_fail": "add a node after 300 failed steps of lessons", "grow_stall": "add at the first stall (50 steps)",
                  "grow_fail_reteach": "grow_fail, then teach all together and remove unneeded nodes",
                  "together": "all tasks together from the start (size reference)"},
            tasks=[f"{f} x {n}" for f in FAMS for n in NS],
            representation="signed inputs, 5-input truth tables, shared answer with signed gate",
            seeds=SEEDS, budget={"max_steps_per_phase": 3000},
            command="taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb003_grow.py",
            script="growing_networks/work/combine/cmb003_grow.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"])))
    done = set()
    if ROWS.exists():
        done = {(r["family"], r["n"], r["seed"]) for r in map(json.loads, ROWS.read_text().splitlines())
                if r["arm"] == "grow_stall"}
    for n in NS:
        for f in FAMS:
            for s in SEEDS:
                if (f, n, s) in done:
                    continue
                with open(ROWS, "a") as fh:
                    for r in one(f, n, s):
                        fh.write(json.dumps(r, default=float) + "\n")
                print("done", f, n, s, flush=True)
    rows = [json.loads(l) for l in ROWS.read_text().splitlines()]
    res = {"arms": {k: {} for k in ARMS}}
    for r in rows:
        d = res["arms"][r["arm"]]
        for m in ("kept", "hidden", "compute", "memory", "added", "grew_tasks"):
            d.setdefault(f"{m}:{r['family']}:{r['n']}", []).append(r[m])
    (HERE / "cmb003_results.json").write_text(json.dumps(res))
    med = statistics.median
    print(f"{'family':<8}{'n':>4}{'arm':>19}{'all kept':>9}{'kept':>6}{'hidden':>7}{'added':>7}{'tasks that grew':>16}{'compute':>10}{'memory':>8}")
    for f in FAMS:
        for n in NS:
            for k in ARMS:
                d = res["arms"][k]
                kk = f"{f}:{n}"
                print(f"{f:<8}{n:>4}{k:>19}{sum(x == n for x in d['kept:' + kk]):>6}/10{med(d['kept:' + kk]):>6g}"
                      f"{med(d['hidden:' + kk]):>7g}{med(d['added:' + kk]):>7g}{med(d['grew_tasks:' + kk]):>16g}"
                      f"{med(d['compute:' + kk]):>10.3g}{med(d['memory:' + kk]):>8g}")
    if a.dry:
        print(json.dumps(protocol.judge(pred, res)))
    else:
        e = protocol.report(EXP, res, agent="combine")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
