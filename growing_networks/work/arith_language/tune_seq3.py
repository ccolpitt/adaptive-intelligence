"""Tuning of the sequential design with weight decay (seeds 7100..7104)."""
import sys, json
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from seq import *
out = {}
for h in [4, 6, 8, 12]:
    for lr in [0.03, 0.1]:
        for wd in [0.01]:
            r = []
            for s in range(7100, 7105):
                net, st, ok = sequential(h, 4, np.random.default_rng(s), lr, 3000, wd=wd)
                r.append((ok, net.compute, st))
            okn = sum(x[0] for x in r)
            med = float(np.median([x[1] if x[0] else np.inf for x in r]))
            out[f"{h},{lr},{wd}"] = (okn, med, float(np.median([x[2] for x in r])))
            print(h, lr, wd, okn, f"{med:.3g}", out[f"{h},{lr},{wd}"][2], flush=True)
json.dump(out, open(__file__.replace(".py", "_results.json"), "w"))
