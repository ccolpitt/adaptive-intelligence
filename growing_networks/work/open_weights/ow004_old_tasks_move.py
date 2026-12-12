"""ow004: does an old task come to use newer nodes? (the person's multiplication example)

After all 32 tasks are taught, for every task t we measure the ablation effect of each
hidden node on t (questions that turn wrong when that node's activation is set to 0).
"Newer share" of t = the sum of effects of nodes born AFTER t was first learned,
divided by the sum over all nodes. Under freezing it is 0 by construction (an old
task's output never reads a later node). Under open weights it is > 0 if old tasks
were re-routed through nodes grown for later tasks. Also counted: the share of old
tasks (all but the last 4) that lean on at least one newer node.

    taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow004_old_tasks_move.py [--dry]
Seeds 400-409, 32 tasks, both families.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import ow  # noqa: E402

EXP = "ow004-old-tasks-use-newer-nodes"
SEEDS = list(range(400, 410))
ARMS = {"freeze": ("freeze", {}), "review": ("review", {"test_every": 10}),
        "mixed": ("mixed", {"k": 2, "policy": "rr"}), "joint8": ("joint", {"jk": 8})}
FAMS = ["random", "related"]
N = 32


def measure(r):
    net, Y = r["net"], r["Y"]
    eff = net.ablate(Y, range(N))            # (H, N)
    shares, leans = [], []
    for t in range(N - 4):
        newer = [j for j in range(net.H) if net.born[j] >= r["learned_id"][t]]
        tot = eff[:, t].clip(min=0).sum()
        nw = eff[newer, t].clip(min=0).sum() if newer else 0
        shares.append(nw / tot if tot > 0 else 0.0)
        leans.append(int(nw > 0))
    return statistics.fmean(shares), statistics.fmean(leans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        *[{"measure": f"newer_share:{f}", "arm": arm, "is": ">", "value": 0.2} for f in FAMS for arm in ("review", "mixed", "joint8")],
        *[{"measure": f"newer_share:{f}", "arm": "freeze", "is": "<=", "value": 0.0, "stat": "max"} for f in FAMS],
    ]}
    if not a.dry:
        from swarm import protocol
        protocol.register(dict(
            id=EXP, agent="open-weights",
            question="With open weights, do old tasks come to rely on hidden nodes grown later for other tasks?",
            hypothesis="Open weights let an old task's output move onto nodes grown later, so a fifth or more of "
                       "an old task's ablation effect sits on newer nodes; under freezing none does.",
            prediction=pred, arms={k: f"{v[0]} {v[1]}" for k, v in ARMS.items()},
            tasks=[f"{f} x {N}" for f in FAMS], representation="signed (+1/-1), cross-entropy",
            seeds=SEEDS, budget={"max_steps_per_phase": 3000},
            command="taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow004_old_tasks_move.py",
            script="growing_networks/work/open_weights/ow004_old_tasks_move.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
        ))
    res = {"arms": {}}
    print(f"{'family':<9}{'arm':<8}{'newer share (median)':>22}{'old tasks leaning on newer':>28}{'hidden':>8}")
    for f in FAMS:
        for name, (arm, P) in ARMS.items():
            sh, le, hid = [], [], []
            for s in SEEDS:
                r = ow.run(arm, f, N, s, P)
                x, y = measure(r)
                sh.append(x), le.append(y), hid.append(r["hidden"])
            d = res["arms"].setdefault(name, {})
            d[f"newer_share:{f}"], d[f"leaning:{f}"], d[f"hidden:{f}"] = sh, le, hid
            print(f"{f:<9}{name:<8}{statistics.median(sh):>22.3f}{statistics.median(le):>28.3f}{statistics.median(hid):>8g}", flush=True)
    (HERE / "ow004_results.json").write_text(json.dumps(res))
    from swarm import protocol
    if a.dry:
        print(json.dumps(protocol.judge(pred, res)))
    else:
        e = protocol.report(EXP, res, agent="open-weights")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
