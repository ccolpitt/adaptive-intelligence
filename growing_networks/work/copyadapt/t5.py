import sys, time
from ccopy import *
tasks = fam("nested", 4)
for variant, frac in [("related",0.5),("frozenrel",0.5),("lastnetr",0.5)]:
    res=[]
    for sd in (100,101,102):
        r = learn_copy(tasks, variant, sd, dict(lr_copy=0.01, lr_fresh_copy=0.01, n0_copy=16, window_copy=1, max_steps=1500, fresh_old=False), frac=frac)
        res.append((r["all_ok"], r["compute"], r["memory"], [s["steps"] for s in r["stages"]], [s.get("n_copy_rows") for s in r["stages"][1:]], [s.get("stored_ok") for s in r["stages"][1:]]))
    print(variant, frac, "ok", sum(x[0] for x in res), "med %.2e"%np.median([x[1] for x in res]), "mem", int(np.median([x[2] for x in res])), [x[3] for x in res], [x[4] for x in res], [x[5] for x in res], flush=True)
