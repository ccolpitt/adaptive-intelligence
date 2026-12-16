"""Usage: hyper.py <out.json> <seeds a-b> [extra cfg json for every run]  -- one number halved or doubled at a time, ladder, learner of arm a.
Base: start 8 neurons, add 4 when stuck (the sp005 setting). Resumable; writes only <out.json>."""
import sys, json, time, os
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dp, sp
import numpy as np
BASE = dict(H=8, lr=0.02, w_scale=0.5, cfg=dict(grow=4, win=30, lpw=4, eps=0.1, tau0=25, drop=0.05, hmax=160, park_n=3, park_drop=0.2, frac=1.0))
SWEEP = [("lpw", 4, 2, 8), ("eps", 0.1, 0.05, 0.2), ("tau0", 25, 12, 50), ("win", 30, 15, 60), ("drop", 0.05, 0.025, 0.1), ("grow", 4, 2, 8),
         ("hmax", 160, 80, 320), ("park_n", 3, 2, 6), ("park_drop", 0.2, 0.1, 0.4), ("frac", 1.0, 0.5, None), ("lr", 0.02, 0.01, 0.04),
         ("H", 8, 4, 16), ("w_scale", 0.5, 0.25, 1.0)]
def configs(extra=None):
    out = {"base": BASE}
    for name, b, lo, hi in SWEEP:
        for tag, v in (("half", lo), ("double", hi)):
            if v is None: continue
            c = json.loads(json.dumps(BASE))
            if name in ("H", "lr", "w_scale"): c[name] = v
            else: c["cfg"][name] = v
            out[f"{name}={v}"] = c
    return out
if __name__ == "__main__":
    out = sys.argv[1]; a, b = sys.argv[2].split("-"); seeds = range(int(a), int(b) + 1)
    extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    tasks = sp.ladder_tasks()
    rows = json.load(open(out)) if os.path.exists(out) else {}
    for name, c in configs().items():
        for s in seeds:
            k = f"{name}|{s}"
            if k in rows: continue
            cfg = dict(c["cfg"], **extra)
            t0 = time.time(); r = dp.full_run(tasks, s, c["H"], "a", cfg, c["lr"], w_scale=c["w_scale"])
            r["secs"] = round(time.time() - t0, 1); r["config"] = name; rows[k] = r
            json.dump(rows, open(out, "w")); print(k, "%.3g" % r["work"], r["n_right"], r["secs"], flush=True)
