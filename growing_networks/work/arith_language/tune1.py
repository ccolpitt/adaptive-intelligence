"""Tuning for step 1 (not registered; tuning seeds 7100..7104). For the all-kinds network and each kind alone,
finds the (hidden size, learning rate) with least median compute to master every sentence."""
import sys, json
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *
D = 4
CAP = 5000
HS = [2, 4, 8, 12, 16, 24, 32, 48, 64, 96]
LRS = [0.01, 0.03, 0.1]
SEEDS = [7100, 7101, 7102, 7103, 7104]


def run(kinds, h, lr, seed):
    rows = all_rows(kinds)
    net = Net(h, D, np.random.default_rng(seed), classes_of(rows))
    s = net.train(rows, CAP, lr)
    return s, net.compute


out = {}
for name, kinds in [("all", KINDS)] + [(k, [k]) for k in KINDS]:
    res = {}
    for h in HS:
        for lr in LRS:
            r = [run(kinds, h, lr, s) for s in SEEDS]
            ok = sum(x[0] is not None for x in r)
            med = float(np.median([x[1] if x[0] is not None else np.inf for x in r]))
            st = float(np.median([x[0] if x[0] is not None else np.inf for x in r]))
            res[f"{h},{lr}"] = (ok, med, st)
            print(name, h, lr, ok, f"{med:.3g}", st, flush=True)
    out[name] = res
    json.dump(out, open(__file__.replace(".py", "_results.json"), "w"))
