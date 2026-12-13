"""Third tuning pass (seeds 7100..7104), with weight decay (lg006/lg007 showed decay lets a 4-neuron network master all kinds and generalise).
Writes tune3_results.json: key 'h,lr,wd' -> (mastered of 5, median compute, median steps)."""
import sys, json
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *
D, CAP = 4, 4000
HS = [1, 2, 3, 4, 6, 8]
LRS = [0.03, 0.1]
WDS = [0.01, 0.03]
SEEDS = [7100, 7101, 7102, 7103, 7104]
out = {}
path = __file__.replace(".py", "_results.json")
for name, kinds in [("all", KINDS)] + [(k, [k]) for k in KINDS]:
    rows = all_rows(kinds)
    out[name] = {}
    for h in HS:
        for lr in LRS:
            for wd in WDS:
                r = []
                for s in SEEDS:
                    net = Net(h, D, np.random.default_rng(s), classes_of(rows))
                    st = net.train(rows, CAP, lr, wd=wd)
                    r.append((st, net.compute))
                ok = sum(x[0] is not None for x in r)
                med = float(np.median([x[1] if x[0] is not None else np.inf for x in r]))
                stm = float(np.median([x[0] if x[0] is not None else np.inf for x in r]))
                out[name][f"{h},{lr},{wd}"] = (ok, med, stm)
                print(name, h, lr, wd, ok, f"{med:.3g}", stm, flush=True)
    json.dump(out, open(path, "w"))
