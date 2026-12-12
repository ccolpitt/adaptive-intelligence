"""ow005: the ow001 comparison with hidden nodes allowed to read earlier hidden nodes
(ow_deep.py). 16 and 32 tasks, both families, seeds 500-509.

    taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow005_deep.py [--dry]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import ow001_main as m  # noqa: E402
import ow_deep  # noqa: E402

EXP = "ow005-open-vs-freeze-hidden-reads-hidden"
SEEDS = list(range(500, 510))
NS = [16, 32]
ARMS = {k: m.ARMS[k] for k in ("together", "freeze", "review", "mixed", "joint8")}
OPEN = ["review", "mixed", "joint8"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        *[{"measure": f"kept:{f}:{n}", "arm": "best_open", "is": ">=", "than_arm": "freeze"} for f in m.FAMS for n in NS],
        *[{"measure": f"work:{f}:{n}", "arm": "best_open", "is": ">", "value": 1.0} for f in m.FAMS for n in NS],
    ]}
    if not a.dry:
        from swarm import protocol
        protocol.register(dict(
            id=EXP, agent="open-weights",
            question="With hidden nodes allowed to read earlier hidden nodes, does freezing still beat open "
                     "weights on work with every task kept?",
            hypothesis="Same as ow001: every arm keeps every task and the best open arm still costs more work "
                       "than freezing, although freezing must now also freeze each frozen node's input cone.",
            prediction=pred, arms={k: f"{v[0]} {v[1]}" for k, v in ARMS.items()},
            tasks=[f"{f} x {n}" for f in m.FAMS for n in NS], representation="signed (+1/-1), cross-entropy",
            seeds=SEEDS, budget={"max_steps_per_phase": 3000},
            command="taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow005_deep.py",
            script="growing_networks/work/open_weights/ow005_deep.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
        ))
    rows = []
    for fam in m.FAMS:
        for n in NS:
            for s in SEEDS:
                for name, (arm, P) in ARMS.items():
                    r = ow_deep.run(arm, fam, n, s, P)
                    rows.append({k: r[k] for k in ("family", "n", "seed", "kept", "hidden", "compute", "memory",
                                                   "steps", "final_params")} | {"arm": name})
            print("done", fam, n, flush=True)
    ref = {(r["family"], r["n"], r["seed"]): r for r in rows if r["arm"] == "freeze"}
    for r in rows:
        f = ref[(r["family"], r["n"], r["seed"])]
        r["work"] = 0.6 * r["compute"] / f["compute"] + 0.4 * r["memory"] / f["memory"]
    (HERE / "ow005_rows.json").write_text(json.dumps(rows))
    print(m.table(rows, ns=NS))
    res = {"arms": {}}
    for r in rows:
        for meas in ("kept", "work", "hidden"):
            res["arms"].setdefault(r["arm"], {}).setdefault(f"{meas}:{r['family']}:{r['n']}", []).append(r[meas])
    for fam in m.FAMS:
        for n in NS:
            for s in SEEDS:
                c = [r for r in rows if r["family"] == fam and r["n"] == n and r["seed"] == s and r["arm"] in OPEN]
                b = sorted(c, key=lambda r: (-r["kept"], r["work"]))[0]
                d = res["arms"].setdefault("best_open", {})
                d.setdefault(f"kept:{fam}:{n}", []).append(b["kept"])
                d.setdefault(f"work:{fam}:{n}", []).append(b["work"])
    (HERE / "ow005_results.json").write_text(json.dumps(res))
    from swarm import protocol
    if a.dry:
        print(json.dumps(protocol.judge(pred, res)))
    else:
        e = protocol.report(EXP, res, agent="open-weights")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
