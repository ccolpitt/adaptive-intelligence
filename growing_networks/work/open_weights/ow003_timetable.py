"""ow003: the best timetable. Within "mixed lessons" (each step trains the new task and k
old tasks), vary k in {1, 2, 4} and how the old tasks are chosen: round-robin (rr),
least recently trained (lru), lowest accuracy at the last test (low; tests every 10
steps, charged). Within "review when slipped", vary how often old tasks are tested:
every 1, 5, 10, 25 or 50 steps (each test is charged). 32 tasks, both families,
seeds 300-309 (fresh). Work is against freeze on the same tasks and seed.

    taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow003_timetable.py [--dry]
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

EXP = "ow003-timetables"
SEEDS = list(range(300, 310))
ARMS = {"freeze": ("freeze", {})}
for te in (1, 5, 10, 25, 50):
    ARMS[f"review_t{te}"] = ("review", {"test_every": te})
for k in (1, 2, 4):
    for pol in ("rr", "lru", "low"):
        ARMS[f"mixed_{pol}_k{k}"] = ("mixed", {"k": k, "policy": pol})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        # testing less often is cheaper while still keeping every task
        *[{"measure": f"work:{f}:32", "arm": "review_t25", "is": "<", "than_arm": "review_t10"} for f in m.FAMS],
        *[{"measure": f"kept:{f}:32", "arm": "review_t25", "is": ">=", "value": 32} for f in m.FAMS],
        # one old task per step, chosen least-recently-trained, is cheaper than two round-robin
        *[{"measure": f"work:{f}:32", "arm": "mixed_lru_k1", "is": "<", "than_arm": "mixed_rr_k2"} for f in m.FAMS],
        # and no timetable makes open weights cheaper than freezing
        *[{"measure": f"work:{f}:32", "arm": arm, "is": ">", "value": 1.0}
          for f in m.FAMS for arm in ARMS if arm != "freeze"],
    ]}
    if not a.dry:
        from swarm import protocol
        protocol.register(dict(
            id=EXP, agent="open-weights",
            question="Which timetable of old lessons, and which test frequency for review, keeps 32 tasks "
                     "for the least work, and does any of them beat freezing?",
            hypothesis="Tests cost compute, so testing every 25 steps beats every 10; fewer old tasks per step "
                       "is cheaper; none beats freezing on work (ow001: open arms cost about 2 to 2.5 times).",
            prediction=pred, arms={k: f"{v[0]} {v[1]}" for k, v in ARMS.items()},
            tasks=[f"{f} x 32" for f in m.FAMS], representation="signed (+1/-1), cross-entropy",
            seeds=SEEDS, budget={"max_steps_per_phase": 3000},
            command="taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow003_timetable.py",
            script="growing_networks/work/open_weights/ow003_timetable.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
        ))
    rows = m.run_all(arms=ARMS, seeds=SEEDS, ns=[32], out=HERE / "ow003_rows.json")
    print(m.table(rows, ns=[32]))
    res = {"arms": {}}
    for r in rows:
        for meas in ("kept", "work", "hidden", "compute", "memory"):
            res["arms"].setdefault(r["arm"], {}).setdefault(f"{meas}:{r['family']}:32", []).append(r[meas])
    (HERE / "ow003_results.json").write_text(json.dumps(res))
    from swarm import protocol
    if a.dry:
        print(json.dumps(protocol.judge(pred, res)))
    else:
        e = protocol.report(EXP, res, agent="open-weights")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
