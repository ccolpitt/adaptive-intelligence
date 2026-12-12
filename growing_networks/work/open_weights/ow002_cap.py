"""ow002: what happens at a fixed size. The hidden layer is capped at the number of
hidden nodes the "together" arm needed on the same tasks and seed (cap x1), and at
1.5 times that (rounded up). Which arm still learns everything?

    taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow002_cap.py [--dry]

Seeds 200-209 (fresh). Everything else as ow001.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import ow  # noqa: E402
import ow001_main as m  # noqa: E402

EXP = "ow002-fixed-size-cap"
SEEDS = list(range(200, 210))
ARMS = {k: v for k, v in m.ARMS.items() if k != "together"}
FACTORS = {"cap1": 1.0, "cap1.5": 1.5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        {"measure": f"kept:{f}:{n}:cap1", "arm": "best_open", "is": ">", "than_arm": "freeze"}
        for f in m.FAMS for n in (16, 32)]}
    if not a.dry:
        from swarm import protocol
        protocol.register(dict(
            id=EXP, agent="open-weights",
            question="If the network may not grow beyond the size that teaching everything together needed, "
                     "does freezing still keep every task, and do open weights?",
            hypothesis="Freezing needs about twice the hidden nodes of 'together' (ow001), so at that cap it "
                       "runs out of room and leaves late tasks unlearned; open arms can reshape old nodes and "
                       "keep more tasks.",
            prediction=pred,
            arms={"freeze/review/mixed/joint2/4/8": "as ow001, hidden nodes capped",
                  "cap1": "cap = hidden nodes of the together arm on the same tasks and seed",
                  "cap1.5": "cap = ceil(1.5 x that)",
                  "best_open": "per run, open arm with most tasks kept then least work (chosen after the fact)"},
            tasks=[f"{f} x {n}" for f in m.FAMS for n in m.NS], representation="signed (+1/-1), cross-entropy",
            seeds=SEEDS, budget={"max_steps_per_phase": 3000, "joint_phase": 6000},
            command="taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow002_cap.py",
            script="growing_networks/work/open_weights/ow002_cap.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
        ))
    tog = {}
    for f in m.FAMS:
        for n in m.NS:
            for s in SEEDS:
                tog[(f, n, s)] = ow.run("together", f, n, s)["hidden"]
    allrows = []
    res = {"arms": {}}
    for cname, fac in FACTORS.items():
        rows = m.run_all(arms=ARMS, seeds=SEEDS, cap=lambda f, n, s: max(1, math.ceil(fac * tog[(f, n, s)])))
        for r in rows:
            r["cap"] = cname
            r["cap_nodes"] = math.ceil(fac * tog[(r["family"], r["n"], r["seed"])])
            res["arms"].setdefault(r["arm"], {}).setdefault(f"kept:{r['family']}:{r['n']}:{cname}", []).append(r["kept"])
            res["arms"][r["arm"]].setdefault(f"work:{r['family']}:{r['n']}:{cname}", []).append(r["work"])
        for f in m.FAMS:
            for n in m.NS:
                for s in SEEDS:
                    c = [r for r in rows if r["family"] == f and r["n"] == n and r["seed"] == s and r["arm"] in m.OPEN]
                    b = sorted(c, key=lambda r: (-r["kept"], r["work"]))[0]
                    res["arms"].setdefault("best_open", {}).setdefault(f"kept:{f}:{n}:{cname}", []).append(b["kept"])
        print(f"\n===== {cname}: hidden nodes capped at {fac} x the together arm's count")
        print(m.table(rows))
        allrows += rows
    (HERE / "ow002_rows.json").write_text(json.dumps(allrows))
    (HERE / "ow002_results.json").write_text(json.dumps(res))
    from swarm import protocol
    if a.dry:
        print(json.dumps(protocol.judge(pred, res)))
    else:
        e = protocol.report(EXP, res, agent="open-weights")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
