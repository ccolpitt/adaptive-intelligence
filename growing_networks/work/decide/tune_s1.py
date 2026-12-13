from dh import *
t0 = time.time()
for fn, n in [("ops", 16), ("nested", 4), ("mixed", 16), ("skills", 16), ("nested", 8)]:
    for t in fam(fn, n):
        c = s1_cfg(t); print(fn, t["name"], c, f"{time.time()-t0:.0f}s", flush=True)
