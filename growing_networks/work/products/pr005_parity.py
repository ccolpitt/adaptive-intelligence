"""pr005: why does one layer of product neurons fail on a three-term task? A smaller case: n-bit parity on tiny numbers.
Inputs: n numbers each +1 or -1 (no one-hot, no operators); answer: two answer nodes, the product of the n inputs is +1 or -1
(the parity). The answer is a polynomial of degree exactly n in the inputs (the single term x1*x2*...*xn). A product neuron is
degree 2 in its inputs, so a layer of them followed by a linear answer cannot give a degree 3 term except through a threshold;
a second layer of product neurons reading the first has degree up to 4.
Arms: p1 (one layer of N product neurons), pp (two layers, N//2 + rest, product), a1 (one layer adding), aa (two layers adding).
Smallest N (1..24) at which >= 8 of 10 runs (seeds 700-709, Adam lr 0.03, <= 6000 steps) get every one of the 2**n questions right.
Command: taskset -c 3 .venv/bin/python growing_networks/work/products/pr005_parity.py [--report]"""
import json, sys, os
from itertools import product as iproduct
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pnet2 import *
OUT = os.path.join(HERE, "pr005_results.json")
SEEDS = list(range(700, 710)); SIZES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24]
ARMS = {"p1": ("p", None), "pp": ("p", "p"), "a1": ("a", None), "aa": ("a", "a")}
NS = [2, 3, 4]


def parity(n):
    x = np.array(list(iproduct([-1.0, 1.0], repeat=n)), dtype=np.float32)
    p = x.prod(1)
    y = np.stack([p, -p], 1).astype(np.float32)
    return torch.tensor(x), torch.tensor(y)


def make(arm, n, N, s):
    s1, s2 = ARMS[arm]
    if s2 is None: return Net2(n, 2, N, 0, s1, "a", seed=s)
    n1 = N // 2
    return Net2(n, 2, n1, N - n1, s1, s2, seed=s)


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for n in NS:
        x, y = parity(n)
        for arm in ARMS:
            key = f"par{n}|{arm}"
            if key in res and res[key].get("done"): continue
            rows = res.get(key, {"sizes": {}, "done": False, "seed_first": {}})
            for N in SIZES:
                if str(N) in rows["sizes"]: r = rows["sizes"][str(N)]
                else:
                    runs = []; fails = 0
                    for s in SEEDS:
                        net = make(arm, n, N, s)
                        st, ok = fit(net, x, y, lr=0.03, max_steps=6000)
                        runs.append((s, st, ok, net.connections()))
                        if ok: rows["seed_first"].setdefault(str(s), N)
                        fails += (not ok)
                        if fails >= 3: break
                    good = [r_ for r_ in runs if r_[2]]
                    r = dict(ok=len(good), tried=len(runs), conns=runs[0][3], steps_med=float(np.median([r_[1] for r_ in good])) if good else None)
                    rows["sizes"][str(N)] = r; res[key] = rows; json.dump(res, open(OUT, "w"), indent=1)
                print(key, N, r, flush=True)
                if r["ok"] >= 8 and r["tried"] == 10: rows["smallest"] = N; break
            rows["done"] = True; res[key] = rows; json.dump(res, open(OUT, "w"), indent=1)


def report():
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm"))); import protocol
    res = json.load(open(OUT)); arms = {a: {} for a in ARMS}
    for n in NS:
        for a in ARMS:
            row = res[f"par{n}|{a}"]
            arms[a][f"neurons_needed:par{n}"] = [row["seed_first"].get(str(s)) for s in SEEDS]
    out = protocol.report("pr005-parity-degree", {"arms": arms}, notes="per seed, first size at which that seed got every question right; None = not within 24.")
    print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:2500])


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
