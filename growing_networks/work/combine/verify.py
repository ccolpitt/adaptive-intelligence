"""Quick check of cmb001 (about 1 minute): re-run the combined learner and its no-lessons reference on three
cells (random 16 tasks, seeds 500 to 502) and compare with the saved rows. A run is deterministic given its seed,
so every figure should match exactly. Exit status 1 if any differs.

    taskset -c 3 .venv/bin/python growing_networks/work/combine/verify.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmb  # noqa: E402

rows = {(r["family"], r["n"], r["seed"], r["arm"]): r
        for r in map(json.loads, (HERE / "cmb001_rows.jsonl").read_text().splitlines())}
bad = 0
for s in (500, 501, 502):
    tog = cmb.run("together", "random", 16, s)
    for arm in ("shared_mixed", "shared_nomix"):
        r = cmb.run(arm, "random", 16, s, cap=tog["hidden"])
        old = rows[("random", 16, s, arm)]
        same = (r["kept"], r["hidden"], round(r["compute"]), round(r["memory"])) == \
               (old["kept"], old["hidden"], round(old["compute"]), round(old["memory"]))
        bad += not same
        print(f"seed {s} {arm:13s} kept {r['kept']:2d} hidden {r['hidden']:2d} compute {r['compute']:.3e} "
              f"memory {r['memory']:.0f}  saved: kept {old['kept']:2d} hidden {old['hidden']:2d} "
              f"compute {old['compute']:.3e}  {'SAME' if same else 'DIFFERENT'}")
sys.exit(1 if bad else 0)
