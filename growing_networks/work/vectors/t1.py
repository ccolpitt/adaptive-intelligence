import time, sys
import numpy as np
from vrun import *
n=5
Y = random_tables(n, 32, np.random.default_rng(10_000+7))
for prot in ["none","freeze","vec"]:
    t0=time.time()
    r,net = run_sequence(7, Y, n, "all", prot)
    print(prot, {k:(v['hidden'],v['learned_when_taught'],v['kept'],round(v['mean_acc'],3),f"{v['compute']:.2e}") for k,v in r['snaps'].items()}, f"{time.time()-t0:.1f}s")
