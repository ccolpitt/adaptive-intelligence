"""pr001: smallest two-hidden-layer network (>=8 of 10 runs learn every question, seeds 100-109) with adding / product /
mixed neurons per layer, on B1..B4 and the calculator. Layer 2 reads inputs + layer 1. N hidden neurons split N//2 / rest.
Arms: aa (adding both layers = control), pp, pa (product layer 1, adding layer 2), ap, mm (each layer half adding half product),
p1 (one layer of N product neurons = the round-six form).
Adam lr 0.03, full batch, <= 8000 steps, check every 25. Work = steps x questions x connections per question.
Command: taskset -c 3 .venv/bin/python growing_networks/work/products/pr001_two_layers.py [--report]
Resumable: pr001_results.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "../brackets"))
from pnet2 import *
import data as bdata
OUT = os.path.join(HERE, "pr001_results.json")
SIZES = [1,2,3,4,5,6,8,10,12,16,20,24,32,48,64]
SEEDS = list(range(100, 110))
TASKS = os.environ.get("TASKS", "B2,B3,B4,B1,calc").split(",")
ARMS = {"pp": ("p", "p"), "p1": ("p", None), "pa": ("p", "a"), "ap": ("a", "p"), "mm": ("m", "m"), "aa": ("a", "a")}
SKIP_BELOW = {("aa", "B2"): 12, ("aa", "B3"): 16, ("aa", "B4"): 16}  # b001 shows adding-only fails far below these
MAXSTEPS = 8000
MAXN = {'p1': 12, 'pa': 24, 'ap': 24, 'mm': 24}  # p1 is the round-six form (failed to 48 there); cap saves hours

def make(arm, t, N, s):
    s1, s2 = ARMS[arm]
    if s2 is None: return Net2(t["D"], t["nout"], N, 0, s1, "a", seed=s)
    n1 = N // 2
    return Net2(t["D"], t["nout"], n1, N - n1, s1, s2, seed=s)

def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in TASKS:
        t = bdata.task(name); Q = len(t["x"])
        for arm in ARMS:
            if name != 'B2' and arm in ('p1', 'pa', 'ap', 'mm'): continue   # time: mixed layers and one layer only on B2
            key = f"{name}|{arm}"
            if key in res and res[key].get("done"): continue
            rows = res.get(key, {"sizes": {}, "done": False, "seed_first": {}})
            for N in SIZES:
                if N > MAXN.get(arm, 64): break
                if N < SKIP_BELOW.get((arm, name), 0): continue
                if str(N) in rows["sizes"]: r = rows["sizes"][str(N)]
                else:
                    runs = []; fails = 0
                    for s in SEEDS:
                        net = make(arm, t, N, s)
                        st, ok = fit(net, t["x"], t["y"], lr=0.03, max_steps=MAXSTEPS)
                        runs.append((s, st, ok, net.connections()))
                        if ok: rows["seed_first"].setdefault(str(s), N)
                        fails += (not ok)
                        if fails >= 3: break
                    good = [x for x in runs if x[2]]; C = runs[0][3]
                    r = dict(ok=len(good), tried=len(runs), conns=C,
                             steps_med=float(np.median([x[1] for x in good])) if good else None,
                             work_med=float(np.median([x[1] * Q * C for x in good])) if good else None)
                    rows["sizes"][str(N)] = r; res[key] = rows
                    json.dump(res, open(OUT, "w"), indent=1)
                print(key, N, r, flush=True)
                if r["ok"] >= 8 and r["tried"] == 10:
                    rows["smallest"] = N; break
            rows["done"] = True; res[key] = rows; json.dump(res, open(OUT, "w"), indent=1)

def report():
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm"))); import protocol
    res = json.load(open(OUT)); arms = {a: {} for a in ARMS}
    for name in TASKS:
        t = bdata.task(name)
        for a in ARMS:
            row = res.get(f"{name}|{a}")
            if not row: continue
            need = [row["seed_first"].get(str(s)) for s in SEEDS]
            arms[a][f"neurons_needed:{name}"] = need
            arms[a][f"compute:{name}"] = [None if H is None else make(a, t, H, 0).connections() for H in need]
    out = protocol.report("pr001-two-layers-of-products", {"arms": arms}, notes="per seed, first size at which that seed learned every question; None = not within 64. N neurons split N//2 and the rest.")
    print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:3000])

if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
