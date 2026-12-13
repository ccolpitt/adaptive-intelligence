from dh import *
t0=time.time()
for t in fam("nested",4): print(t["name"], len(active(t)), s1_cfg(t), f"{time.time()-t0:.0f}s", flush=True)
