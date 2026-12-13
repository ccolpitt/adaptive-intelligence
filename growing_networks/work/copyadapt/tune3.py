import sys, time
from ccopy import *
tasks = fam("nested", 4); out = open("tune3.log", "a")
for variant, lrc in [("lastnet", 0.01), ("lastnet", 0.03), ("allhidden", 0.01), ("related", 0.01), ("lastlayer", 0.01)]:
    res = []
    for sd in (100, 101, 102):
        t0 = time.time(); r = learn_copy(tasks, variant, sd, dict(lr_copy=lrc, lr_fresh_copy=lrc, n0_copy=16, window_copy=1, max_steps=1500))
        res.append((r["all_ok"], r["compute"], r["memory"], [s["steps"] for s in r["stages"]], round(time.time() - t0)))
    print(variant, lrc, "ok", sum(x[0] for x in res), "med compute %.2e" % np.median([x[1] for x in res]), "mem", int(np.median([x[2] for x in res])), [x[3] for x in res], [x[4] for x in res], file=out, flush=True)
