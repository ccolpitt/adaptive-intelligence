"""b001: smallest network (hidden neurons) at which >=8 of 10 runs learn every question, adding-only vs signed gate.
Seeds 100-109. lr 0.03 Adam, max 8000 steps, check every 25. Layered: layer 2 reads inputs + layer 1.
Command: taskset -c 0 .venv/bin/python growing_networks/work/brackets/b001_smallest.py [arm ...]
Resumable: results in b001_results.json."""
import json, sys, os, time
import numpy as np
from data import *; from bnet import *
OUT = os.path.join(os.path.dirname(__file__), "b001_results.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
SIZES = [1,2,3,4,5,6,8,10,12,16,20,24,32,48,64]
SEEDS = range(100, 110)
arms = sys.argv[1:] or ["add", "gate"]
for name in os.environ.get("TASKS", "calc,B1,B2,B3,B4").split(","):
    t = task(name); Q = len(t["x"])
    for arm in arms:
        key = f"{name}|{arm}"
        if key in res and res[key].get("done"): continue
        rows = res.get(key, {"sizes": {}, "done": False})
        passed_at = None
        for N in SIZES:
            if str(N) in rows["sizes"]:
                r = rows["sizes"][str(N)]
            else:
                runs = []; fails = 0
                for s in SEEDS:
                    n1, n2 = split(N)
                    net = Net(t["D"], t["nout"], n1, n2, t["gate"] if arm in ("gate", "pre") else None, seed=s, mode="pre" if arm == "pre" else "out")
                    steps, ok = fit(net, t["x"], t["y"], lr=0.03, max_steps=8000)
                    runs.append((steps, ok, net.connections()))
                    fails += (not ok)
                    if fails >= 3: break
                good = [r_ for r_ in runs if r_[1]]
                C = runs[0][2]
                r = dict(ok=len(good), tried=len(runs), conns=C,
                         steps_med=float(np.median([a for a, _, _ in good])) if good else None,
                         work_med=float(np.median([a * Q * C * 1.04 for a, _, _ in good])) if good else None,
                         params=C)
                rows["sizes"][str(N)] = r
                res[key] = rows; json.dump(res, open(OUT, "w"), indent=1)
            print(key, N, r, flush=True)
            if r["ok"] >= 8 and r["tried"] == 10 and passed_at is None:
                passed_at = N
            if passed_at is not None and N >= passed_at and list(SIZES).index(N) >= list(SIZES).index(passed_at) + 1:
                break
        rows["smallest"] = passed_at; rows["done"] = True
        res[key] = rows; json.dump(res, open(OUT, "w"), indent=1)
