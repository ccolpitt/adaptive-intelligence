"""tuning (seeds 9100-9102, never used for reported results): last symbol of all 235 sentences, 5 memory designs, several sizes."""
import sys, json, itertools, numpy as np
from sl8 import *
rows = all_rows(KINDS); cls = classes_of(rows, last_only=True)
arms = {"none": (None, 0), "own": ("own", 0), "full": ("full", 0), "win2": (None, 2), "win3": (None, 3), "win4": (None, 4), "win5": (None, 5)}
out = {}
for name, (rec, win) in arms.items():
    for h in (6, 12, 20, 32):
        for lr in (0.03,):
            res = []
            for seed in (9100, 9101, 9102):
                net = Net(h, 4, np.random.default_rng(seed), cls, K=5, rec=rec, win=win)
                s = net.train(rows, 2500, lr, last_only=True)
                res.append((s, net.compute))
            ok = [r for r in res if r[0] is not None]
            out[f"{name},{h},{lr}"] = (len(ok), float(np.median([r[1] for r in ok])) if ok else None, float(np.median([r[0] for r in ok])) if ok else None)
            print(name, h, lr, out[f"{name},{h},{lr}"], flush=True)
json.dump(out, open("tune1_results.json", "w"))
