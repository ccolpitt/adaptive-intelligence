"""ow007: confirm on fresh seeds (700-709) what ow006 found: at a fixed size equal to the
together arm's hidden count, open weights with mixed lessons (new task + the 2 old tasks
with the lowest accuracy at the last test, tests every 10 steps) keep more tasks than
freezing AND cost less work. 16 and 32 tasks, both families, caps x1 and x1.5.

    taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow007_confirm_cap.py [--dry]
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

EXP = "ow007-confirm-open-wins-at-fixed-size"
SEEDS = list(range(700, 710))
FAMS = ["random", "related"]
NS = [16, 32]
CAPS = {"cap1": 1.0, "cap1.5": 1.5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        *[{"measure": f"kept:{f}:{n}:cap1", "arm": "mixed_low", "is": ">", "than_arm": "freeze"} for f in FAMS for n in NS],
        *[{"measure": f"work:{f}:{n}:cap1", "arm": "mixed_low", "is": "<", "value": 1.0} for f in FAMS for n in NS],
    ]}
    if not a.dry:
        from swarm import protocol
        protocol.register(dict(
            id=EXP, agent="open-weights",
            question="At a fixed size, do open weights with mixed lessons of the weakest old tasks keep more tasks "
                     "than freezing for less work?",
            hypothesis="ow006 (one set of 10 seeds, 32 tasks): mixed lessons kept all 32 on 7-8 of 10 runs at 0.90 "
                       "to 0.96 of freezing's work, while freezing kept all on 0 of 10. Expected to hold on fresh "
                       "seeds at 16 and 32 tasks at cap x1; at cap x1.5 freezing has room and should be cheaper again.",
            prediction=pred,
            arms={"freeze": "freeze, capped", "mixed_low": "open, new task + 2 lowest-accuracy old tasks per step"},
            tasks=[f"{f} x {n}" for f in FAMS for n in NS], representation="signed (+1/-1), cross-entropy",
            seeds=SEEDS, budget={"max_steps_per_phase": 3000},
            command="taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow007_confirm_cap.py",
            script="growing_networks/work/open_weights/ow007_confirm_cap.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
        ))
    res = {"arms": {}}
    rows = []
    for f in FAMS:
        for n in NS:
            for s in SEEDS:
                tog = ow.run("together", f, n, s)["hidden"]
                for cname, fac in CAPS.items():
                    cap = max(1, math.ceil(fac * tog))
                    fr = ow.run("freeze", f, n, s, {}, cap=cap)
                    mx = ow.run("mixed", f, n, s, {"k": 2, "policy": "low"}, cap=cap)
                    for arm, r in (("freeze", fr), ("mixed_low", mx)):
                        w = 0.6 * r["compute"] / fr["compute"] + 0.4 * r["memory"] / fr["memory"]
                        d = res["arms"].setdefault(arm, {})
                        for meas, v in (("kept", r["kept"]), ("work", w), ("hidden", r["hidden"]),
                                        ("compute", r["compute"]), ("memory", r["memory"])):
                            d.setdefault(f"{meas}:{f}:{n}:{cname}", []).append(v)
            print("done", f, n, flush=True)
    (HERE / "ow007_results.json").write_text(json.dumps(res))
    med = statistics.median
    print(f"{'family':<9}{'tasks':>6}{'cap':>8}{'arm':>11}{'all kept':>10}{'kept':>6}{'hidden':>8}{'compute':>11}{'memory':>8}{'work':>7}")
    for f in FAMS:
        for n in NS:
            for c in CAPS:
                for arm in ("freeze", "mixed_low"):
                    d = res["arms"][arm]
                    k = f"{f}:{n}:{c}"
                    print(f"{f:<9}{n:>6}{c:>8}{arm:>11}{sum(x == n for x in d['kept:' + k]):>6}/10 {med(d['kept:' + k]):>6g}"
                          f"{med(d['hidden:' + k]):>8g}{med(d['compute:' + k]):>11.3g}{med(d['memory:' + k]):>8g}{med(d['work:' + k]):>7.2f}")
    from swarm import protocol
    if a.dry:
        print(json.dumps(protocol.judge(pred, res)))
    else:
        e = protocol.report(EXP, res, agent="open-weights")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
