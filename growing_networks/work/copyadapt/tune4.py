import sys, time
from ccopy import *
tasks = fam("nested", 4); out = open("tune4.log", "a")
for eps in [0.05, 0.2, 0.5, 1.0]:
    res = []
    for sd in (100, 101, 102):
        r = learn_copy(tasks, "allmerge", sd, dict(lr_copy=0.01, lr_fresh_copy=0.01, n0_copy=16, window_copy=1, max_steps=1500), eps=eps)
        res.append((r["all_ok"], r["compute"], r["memory"], [(s.get("merged"), s.get("n_copy_blocks")) for s in r["stages"][1:]], [s["steps"] for s in r["stages"]]))
    print("allmerge eps", eps, "ok", sum(x[0] for x in res), "med compute %.2e" % np.median([x[1] for x in res]), "mem", int(np.median([x[2] for x in res])), [x[3] for x in res], [x[4] for x in res], file=out, flush=True)
print(res and r["stages"][1].get("dist"), file=out)
