import sys, time, itertools
from ccopy import *
tasks = fam("nested", 4); out = open("tune1.log", "a")
for variant in ["all", "frozen"]:
    for lr, n0, win in [(0.03,16,1),(0.1,16,1),(0.01,16,1),(0.03,24,1),(0.03,16,2)]:
        res = []
        for sd in (100, 101, 102):
            r = learn_copy(tasks, variant, sd, dict(lr_copy=lr, n0_copy=n0, window_copy=win, max_steps=1500))
            res.append((r["all_ok"], r["compute"], r["memory"], [s["steps"] for s in r["stages"]]))
        print(variant, lr, n0, win, "ok", sum(x[0] for x in res), "med compute %.2e" % np.median([x[1] for x in res]), "mem", int(np.median([x[2] for x in res])), [x[3] for x in res], file=out, flush=True)
