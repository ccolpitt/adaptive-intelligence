"""p005: back to the calculator. Smallest one-hidden-layer network (>=8 of 10 runs, seeds 100-109, Adam lr 0.03, <= 8000 steps)
for the calculator (a op b, a,b 0..3; 48 questions), B1 (two terms; 27) and B2 (three terms; 243): adding only, signed gate on
the operator inputs, true product (both sums read all inputs), restricted product (second sum reads only the operator inputs).
Uses the task layouts of growing_networks/work/brackets/data.py (imported, not changed).
Command: taskset -c 4 .venv/bin/python growing_networks/work/pointer/p005_calc.py [--report]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "../brackets"))
from pnet import *
import data as bdata
OUT = os.path.join(HERE, "p005_results.json")
SIZES = [1,2,3,4,5,6,8,10,12,16,20,24,32,48]
SEEDS = list(range(100, 110))
TASKS = ["calc", "B1", "B2"]
ARMS = ["add", "gate", "prod", "prodq"]
MAXSTEPS = 8000


def make(arm, t, H, s):
    D, no, gc = t["D"], t["nout"], t["gate"]
    if arm == "add": return Net(D, no, na=H, seed=s)
    if arm == "gate": return Net(D, no, ng=H, gate_cols=gc, seed=s)
    if arm == "prod": return Net(D, no, np_=H, seed=s)
    return Net(D, no, np_=H, gate_cols=gc, restricted=True, seed=s)


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in TASKS:
        t = bdata.task(name); Q = len(t["x"])
        for arm in ARMS:
            key = f"{name}|{arm}"
            if key in res and res[key].get("done"): continue
            rows = res.get(key, {"sizes": {}, "done": False, "seed_first": {}})
            for H in SIZES:
                if str(H) in rows["sizes"]: r = rows["sizes"][str(H)]
                else:
                    runs = []; fails = 0
                    for s in SEEDS:
                        net = make(arm, t, H, s)
                        st, ok = fit(net, t["x"], t["y"], lr=0.03, max_steps=MAXSTEPS)
                        runs.append((s, st, ok, net.connections()))
                        if ok: rows["seed_first"].setdefault(str(s), H)
                        fails += (not ok)
                        if fails >= 3: break
                    good = [x for x in runs if x[2]]; C = runs[0][3]
                    r = dict(ok=len(good), tried=len(runs), conns=C,
                             steps_med=float(np.median([x[1] for x in good])) if good else None,
                             work_med=float(np.median([x[1] * Q * C for x in good])) if good else None)
                    rows["sizes"][str(H)] = r; res[key] = rows
                    json.dump(res, open(OUT, "w"), indent=1)
                print(key, H, r, flush=True)
                if r["ok"] >= 8 and r["tried"] == 10:
                    rows["smallest"] = H; break
            rows["done"] = True; res[key] = rows; json.dump(res, open(OUT, "w"), indent=1)


def report():
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm"))); import protocol
    res = json.load(open(OUT)); arms = {a: {} for a in ARMS}
    for name in TASKS:
        t = bdata.task(name)
        for a in ARMS:
            if f"{name}|{a}" not in res: continue
            row = res[f"{name}|{a}"]; need, comp = [], []
            for s in SEEDS:
                H = row["seed_first"].get(str(s))
                need.append(H); comp.append(None if H is None else make(a, t, H, 0).connections())
            arms[a][f"neurons_needed:{name}"] = need; arms[a][f"compute:{name}"] = comp
    out = protocol.report("p005-product-on-calculator", {"arms": arms}, notes="per seed, first size at which that seed learned every question; one hidden layer (not the two-layer network of brackets).")
    print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:2500])


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
