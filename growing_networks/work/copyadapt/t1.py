import sys, time
from ccopy import *
tasks = fam("nested", 4)
print([(t["name"], len(t["x"])) for t in tasks])
for v in ["frozen","all"]:
    t0=time.time(); r = learn_copy(tasks, v, 300)
    print(v, r["all_ok"], f"{r['compute']:.3e}", r["memory"], r["neurons"], round(time.time()-t0,1))
    for s in r["stages"]: print({k:s[k] for k in s if k not in ("trial",)})
r = learn(tasks, "fresh_w", 300, HPC); print("fresh_w", r["all_ok"], f"{r['compute']:.3e}", r["memory"], [ (s['steps']) for s in r['stages']])
