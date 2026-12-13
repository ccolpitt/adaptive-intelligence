"""sp003: the ladder with a copy of a known task and a coin-flip task added. Usage: sp_extras.py <out.json> <seeds>"""
import sys, json, time
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sp
out = Path(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]
rows = json.loads(out.read_text()) if out.exists() else {}
GROW = dict(grow=4, win=30)
ARMS = {"plain_grow": (("",), 8, GROW, 30000), "extras_grow": (("copy_one_more", "random_equal"), 8, GROW, 30000),
        "extras_fixed12": (("copy_one_more", "random_equal"), 12, dict(grow=0), 6000)}
for a, (ex, H, cfg, cap) in ARMS.items():
    tasks = sp.ladder_tasks(tuple(e for e in ex if e))
    for s in seeds:
        k = f"{a}|{s}"
        if k in rows: continue
        t0 = time.time(); r = sp.run_sp(tasks, s, H, cfg, cap=cap); r["arm"] = a; r["secs"] = round(time.time() - t0, 1); rows[k] = r
        out.write_text(json.dumps(rows))
        print(k, r["solved"], r["steps"], "%.3g" % r["work"], "H_end", r["H_end"], "parked", r["parked"], r["secs"], "s", flush=True)
