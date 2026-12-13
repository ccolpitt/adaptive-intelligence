"""sp006: the ladder plus a task that cannot be learned at the network's size: the questions of B3 (486 of them, 13 answer bits each) with a fair coin flip as every answer bit.
Usage: sp_hard.py <out.json> <seeds>"""
import sys, json, time
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import sp
out = Path(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]
rows = json.loads(out.read_text()) if out.exists() else {}
D = sp.CC.data()
def tasks_with_hard():
    d = sp.ladder_tasks()
    X, Y, m = D["B3"]
    d["coinflip_B3"] = (X, np.where(np.random.default_rng(778).random(Y.shape) < 0.5, 1.0, -1.0), m)
    return d
ARMS = {"park_on": (dict(grow=4, win=30), 30000), "park_off": (dict(grow=4, win=30, park=False), 8000), "plain_grow": (dict(grow=4, win=30), 30000)}
for a, (cfg, cap) in ARMS.items():
    tasks = tasks_with_hard() if a != "plain_grow" else sp.ladder_tasks()
    for s in seeds:
        k = f"{a}|{s}"
        if k in rows: continue
        t0 = time.time(); r = sp.run_sp(tasks, s, 8, cfg, cap=cap); r["arm"] = a; r["secs"] = round(time.time() - t0, 1); rows[k] = r
        out.write_text(json.dumps(rows))
        print(k, r["solved"], r["steps"], "%.3g" % r["work"], "H_end", r["H_end"], "parked", r["parked"], "share_hard", round(r["task_work"].get("coinflip_B3", 0) / r["work"], 3), r["secs"], "s", flush=True)
