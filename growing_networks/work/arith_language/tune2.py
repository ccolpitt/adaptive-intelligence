"""Second tuning pass (seeds 7100..7104): the first pass had its best learning rate (0.1) at the edge of the grid.
Adds learning rates 0.3 and 1.0 and extra sizes, and merges into tune1_results.json."""
import sys, json
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *
D = 4
CAP = 2000
HS = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 48]
LRS = [0.1, 0.3, 1.0]
SEEDS = [7100, 7101, 7102, 7103, 7104]
path = __file__.replace("tune2.py", "tune1_results.json")
out = json.load(open(path))
for name, kinds in [("all", KINDS)] + [(k, [k]) for k in KINDS]:
    rows = all_rows(kinds)
    for h in [x for x in HS if (x >= 12 if name == "all" else x <= 24)]:
        for lr in LRS:
            key = f"{h},{lr}"
            if key in out[name]:
                continue
            r = []
            for s in SEEDS:
                net = Net(h, D, np.random.default_rng(s), classes_of(rows))
                st = net.train(rows, CAP, lr)
                r.append((st, net.compute))
            ok = sum(x[0] is not None for x in r)
            med = float(np.median([x[1] if x[0] is not None else np.inf for x in r]))
            stm = float(np.median([x[0] if x[0] is not None else np.inf for x in r]))
            out[name][key] = (ok, med, stm)
            print(name, h, lr, ok, f"{med:.3g}", stm, flush=True)
    json.dump(out, open(path, "w"))
