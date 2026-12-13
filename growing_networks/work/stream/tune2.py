"""tuning (seeds 9100-9102): predict every next symbol. Steps to get every determined position right, and the loss gap after 2000 steps."""
import sys, json, numpy as np
from sl8 import *
rows = all_rows(KINDS); cls = classes_of(rows)
ent, det, cnt = entropy_table(rows)
print("entropy by position", ent.round(3), "determined fraction", det.mean(0).round(2), flush=True)
grid = {"win3": (None, 3, (24, 32)), "win4": (None, 4, (24, 32)), "full": ("full", 0, (16, 24, 32)), "own": ("own", 0, (64,))}
out = {}
for name, (rec, win, sizes) in grid.items():
    for h in sizes:
        for lr in (0.03, 0.06):
            res = []
            for seed in (9100, 9101, 9102):
                net = Net(h, 4, np.random.default_rng(seed), cls, K=5, rec=rec, win=win)
                net.done_compute = None
                s = net.train(rows, 2000, lr, stop="det", keep_going=True)
                lp, _ = net.loss_by_position(rows)
                res.append((s, net.done_compute, float((lp - ent).sum())))
            ok = [r for r in res if r[0] is not None]
            out[f"{name},{h},{lr}"] = (len(ok), float(np.median([r[1] for r in ok])) if ok else None, float(np.median([r[0] for r in ok])) if ok else None, float(np.mean([r[2] for r in res])))
            print(name, h, lr, out[f"{name},{h},{lr}"], flush=True)
json.dump(out, open("tune2_results.json", "w"))
