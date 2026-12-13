"""cmb005: with the improved design (threshold 0.1 plus direct columns), does a little spare room make every run keep
every task? 32 tasks, random and related, size x1 (what teaching all together needed) and x1.5 (rounded up).

    taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb005_room.py [--dry]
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
import cmb_direct as cd  # noqa: E402

EXP = "cmb005-spare-room"
SEEDS = list(range(900, 910))
FAMS = ["random", "related"]
N = 32
P = {"thr": 0.1, "direct": True}
ROWS = HERE / "cmb005_rows.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pred = {"all": [
        *[{"measure": f"kept:{f}:x1.5", "arm": "direct_thr01", "stat": "min", "is": ">=", "value": N} for f in FAMS],
        *[{"measure": f"compute:{f}:x1.5", "arm": "direct_thr01", "is": "<", "than_arm": "direct_thr01_x1"} for f in FAMS],
    ]}
    # the second kind of arm name is only for the judge: x1 results are stored under arm direct_thr01_x1
    from swarm import protocol
    if not a.dry and EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="combine",
            question="With threshold 0.1 and direct columns, does 1.5 times the minimum size make every one of 10 runs keep all 32 "
                     "tasks, and is it then cheaper in compute than the minimum size?",
            hypothesis="At the minimum size (cmb004) 8 to 9 of 10 runs keep all 32 tasks; the failed lessons are expensive. With "
                       "half as many spare neurons every run should keep all tasks, and the failed lessons should disappear, "
                       "so compute should fall. Refuted if any run at x1.5 loses a task, or compute does not fall at the median.",
            prediction=pred,
            arms={"direct_thr01": "size x1.5 (rounded up)", "direct_thr01_x1": "size x1"},
            tasks=[f"{f} x {N}" for f in FAMS],
            representation="signed inputs, 5-input truth tables, shared answer with signed gate, threshold 0.1, direct columns",
            seeds=SEEDS, budget={"max_steps_per_phase": 3000},
            command="taskset -c 3 .venv/bin/python growing_networks/work/combine/cmb005_room.py",
            script="growing_networks/work/combine/cmb005_room.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"])))
    done = set()
    if ROWS.exists():
        done = {(r["family"], r["seed"]) for r in map(json.loads, ROWS.read_text().splitlines())}
    for f in FAMS:
        for s in SEEDS:
            if (f, s) in done:
                continue
            tog = cd.run("together", f, N, s, P=P)
            row = {"family": f, "seed": s, "together_hidden": tog["hidden"]}
            for tag, fac in (("x1", 1.0), ("x1.5", 1.5)):
                cap = max(1, math.ceil(fac * tog["hidden"]))
                r = cd.run("shared_mixed", f, N, s, P=P, cap=cap)
                row[tag] = {k: r[k] for k in ("kept", "hidden", "compute", "memory", "fails", "per_answer")}
            with open(ROWS, "a") as fh:
                fh.write(json.dumps(row, default=float) + "\n")
            print("done", f, s, flush=True)
    rows = [json.loads(l) for l in ROWS.read_text().splitlines()]
    res = {"arms": {"direct_thr01": {}, "direct_thr01_x1": {}}}
    for r in rows:
        for arm, tag in (("direct_thr01", "x1.5"), ("direct_thr01_x1", "x1")):
            for m in ("kept", "hidden", "compute", "memory", "fails", "per_answer"):
                res["arms"][arm].setdefault(f"{m}:{r['family']}:x1.5", []).append(r[tag][m])
    (HERE / "cmb005_results.json").write_text(json.dumps(res))
    med = statistics.median
    print(f"{'family':<8}{'size':>6}{'all kept':>9}{'kept':>6}{'hidden':>7}{'compute':>10}{'memory':>8}{'failed phases':>14}")
    for f in FAMS:
        for arm, tag in (("direct_thr01_x1", "x1"), ("direct_thr01", "x1.5")):
            d = res["arms"][arm]
            kk = f"{f}:x1.5"
            print(f"{f:<8}{tag:>6}{sum(x == N for x in d['kept:' + kk]):>6}/10{med(d['kept:' + kk]):>6g}{med(d['hidden:' + kk]):>7g}"
                  f"{med(d['compute:' + kk]):>10.3g}{med(d['memory:' + kk]):>8g}{med(d['fails:' + kk]):>14g}")
    if a.dry:
        print(json.dumps(protocol.judge(pred, res)))
    else:
        e = protocol.report(EXP, res, agent="combine")
        print("verdict", e["verdict"], json.dumps(e["judge"]))


if __name__ == "__main__":
    main()
