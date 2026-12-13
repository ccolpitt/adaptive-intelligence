import sys, time
from ccopy import *
tasks = fam("nested", 4); out = open("tune2.log", "a")
for variant in ["all", "lastnet"]:
    for lrc, lrf, n0 in [(0.01,0.03,16),(0.01,0.1,16),(0.003,0.1,16),(0.01,0.03,24)]:
        res = []
        for sd in (100, 101, 102):
            r = learn_copy(tasks, variant, sd, dict(lr_copy=lrc, lr_fresh_copy=lrf, n0_copy=n0, window_copy=1, max_steps=1500))
            res.append((r["all_ok"], r["compute"], r["memory"], [s["steps"] for s in r["stages"]]))
        print(variant, lrc, lrf, n0, "ok", sum(x[0] for x in res), "med compute %.2e" % np.median([x[1] for x in res]), "mem", int(np.median([x[2] for x in res])), [x[3] for x in res], file=out, flush=True)
