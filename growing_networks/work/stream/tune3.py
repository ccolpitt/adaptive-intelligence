"""tuning (seeds 9100-9102): held-back sentences, small networks with weight decay, last symbol only, trained on two thirds of each kind."""
import sys, json, numpy as np
from sl8 import *
cls = classes_of(all_rows(KINDS), last_only=True)
grid = [("full", 0, 4), ("full", 0, 8), (None, 3, 4), (None, 3, 8), (None, 3, 24), ("full", 0, 24)]
out = {}
for rec, win, h in grid:
    for wd in (0.0, 0.01):
        res = []
        for seed in (9100, 9101, 9102):
            tr, hb = split_by_kind(KINDS, np.random.default_rng(seed))
            net = Net(h, 4, np.random.default_rng(seed), cls, K=4, rec=rec, win=win)
            s = net.train(tr, 5000, 0.03, last_only=True, wd=wd)
            res.append((s, net.acc_last(hb)))
        k = f"{rec},{win},{h},{wd}"
        out[k] = (sum(r[0] is not None for r in res), float(np.mean([r[1] for r in res])))
        print(k, out[k], res, flush=True)
json.dump(out, open("tune3_results.json", "w"))
