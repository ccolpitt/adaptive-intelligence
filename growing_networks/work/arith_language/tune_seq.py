"""Tuning of the sequential design (seeds 7100..7104): hidden size and learning rate with least median compute, all 5 of 5 mastered."""
import sys, json
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from seq import *
out = {}
for h in [12, 20, 32, 48]:
    for lr in [0.003, 0.01, 0.03, 0.1]:
        r = []
        for s in range(7100, 7105):
            net, st, ok = sequential(h, 4, np.random.default_rng(s), lr, 4000)
            r.append((ok, net.compute, st))
        okn = sum(x[0] for x in r)
        med = float(np.median([x[1] if x[0] else np.inf for x in r]))
        out[f"{h},{lr}"] = (okn, med, float(np.median([x[2] for x in r])))
        print(h, lr, okn, f"{med:.3g}", out[f"{h},{lr}"][2], flush=True)
json.dump(out, open(__file__.replace(".py", "_results.json"), "w"))
