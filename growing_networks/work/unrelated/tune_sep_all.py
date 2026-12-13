import sys, time
from ur import *
fam, n = sys.argv[1], int(sys.argv[2])
t0 = time.time()
for t in family(fam, n):
    r = tune_sep(fam, t); print(fam, t["name"], r["N"], r["lr"], f"{r['med']:.2e}" if r["med"] else None, f"{time.time()-t0:.0f}s", flush=True)
