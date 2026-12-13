"""p004: does a softmax group (with one circuit shared by every position) make the pointer task need a network whose size
does not grow with k? Pointer given as a 3-bit code (so the input width of the attention arms does not grow with k).
Arms: add, prod (flat, one hidden layer; size = hidden neurons), attn_softmax, attn_sigmoid, attn_raw (size = d, the
length of the query and key vectors). Tasks P{k}V{V}; flat arms only V=2. Seeds 100-109, Adam lr 0.03, <= 4000 steps.
Command: taskset -c 4 .venv/bin/python growing_networks/work/pointer/p004_softmax.py   [--report]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pnet import *
from attn import Attn
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "p004_results.json")
SEEDS = list(range(100, 110))
FLAT = [1,2,3,4,5,6,8,10,12,16,20,24,32]
DS = [1,2,3,4,5,6]
TASKS = [(2,2),(4,2),(8,2),(2,3),(4,3),(8,3)]
ARMS = ["attn_softmax", "attn_sigmoid", "attn_raw", "add", "prod"]
MAXSTEPS = 4000


def make(arm, t, size, s, k, V):
    if arm == "add": return Net(t["D"], t["nout"], na=size, seed=s)
    if arm == "prod": return Net(t["D"], t["nout"], np_=size, seed=s)
    return Attn(k, V, 3, size, arm.split("_")[1], seed=s)


def stored(net):
    return net.n_params() if isinstance(net, Attn) else net.connections()


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for (k, V) in TASKS:
        t = pointer_task(k, V, code=True); name = f"P{k}V{V}"
        for arm in ARMS:
            if arm in ("add", "prod") and V == 3: continue
            key = f"{name}|{arm}"
            if key in res and res[key].get("done"): continue
            rows = res.get(key, {"sizes": {}, "done": False, "seed_first": {}})
            for H in (DS if arm.startswith("attn") else FLAT):
                if str(H) in rows["sizes"]: r = rows["sizes"][str(H)]
                else:
                    runs = []; fails = 0
                    for s in SEEDS:
                        net = make(arm, t, H, s, k, V)
                        st, ok = fit(net, t["x"], t["y"], lr=0.03, max_steps=MAXSTEPS)
                        runs.append((s, st, ok, net.connections(), stored(net)))
                        if ok: rows["seed_first"].setdefault(str(s), H)
                        fails += (not ok)
                        if fails >= 3: break
                    good = [x for x in runs if x[2]]
                    r = dict(ok=len(good), tried=len(runs), conns=runs[0][3], stored=runs[0][4],
                             steps_med=float(np.median([x[1] for x in good])) if good else None)
                    rows["sizes"][str(H)] = r; res[key] = rows
                    json.dump(res, open(OUT, "w"), indent=1)
                print(key, H, r, flush=True)
                if r["ok"] >= 8 and r["tried"] == 10:
                    rows["smallest"] = H; break
            rows["done"] = True; res[key] = rows; json.dump(res, open(OUT, "w"), indent=1)


def report():
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../swarm"))); import protocol
    res = json.load(open(OUT)); arms = {a: {} for a in ARMS}
    for (k, V) in TASKS:
        name = f"P{k}V{V}"; t = pointer_task(k, V, code=True)
        for a in ARMS:
            if f"{name}|{a}" not in res: continue
            row = res[f"{name}|{a}"]; need, par, comp = [], [], []
            for s in SEEDS:
                H = row["seed_first"].get(str(s))
                need.append(H)
                n = None if H is None else make(a, t, H, 0, k, V)
                par.append(None if n is None else stored(n)); comp.append(None if n is None else n.connections())
            arms[a][f"size:{name}"] = need; arms[a][f"stored:{name}"] = par; arms[a][f"compute:{name}"] = comp
    for a in ARMS:
        r = []
        for x8, x2 in zip(arms[a].get("stored:P8V2", []), arms[a].get("stored:P2V2", [])):
            r.append(None if x8 is None or x2 is None else x8 / x2)
        arms[a]["stored_ratio_k8_over_k2"] = r
    out = protocol.report("p004-softmax-group", {"arms": arms}, notes="size = hidden neurons (flat arms) or d (attention arms); stored = stored numbers; compute = connections per question. Per seed first size at which that seed learned every question.")
    print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:3000])


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
