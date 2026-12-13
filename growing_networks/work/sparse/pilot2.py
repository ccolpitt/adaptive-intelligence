import sys, time, numpy as np
from splib import *
for kind in ("struct","random"):
    for seed in (100,101):
        Y, skill = make_tasks(kind, seed)
        for act in ("tanh","relu"):
            t=time.time()
            r = separate(Y, 6, seed, act)
            print(kind, seed, act, "kept", r["kept"], "hidden mean %.2f"%np.mean(r["hidden"]), "train ch %.2e ho %.2e"%(r["charged"], r["honest"]), "perq ch %.1f ho %.1f"%(r["q_charged"], r["q_honest"]), "params", r["params"], "%.0fs"%(time.time()-t), flush=True)
