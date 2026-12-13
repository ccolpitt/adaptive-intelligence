import sys, time, numpy as np
from splib import *
kind = sys.argv[1]; arms = sys.argv[2].split(","); H=int(sys.argv[3]); lam = float(sys.argv[4]) if len(sys.argv)>4 else None
lr = float(sys.argv[5]) if len(sys.argv)>5 else 0.03
for seed in (100,101):
    Y, skill = make_tasks(kind, seed)
    for arm in arms:
        t=time.time()
        net = Shared(6, Y.shape[1], H, arm, seed, lam=lam)
        r = net.train(Y, max_steps=6000, lr=lr)
        fr = net.firing_report(skill)
        print(kind, seed, arm, H, "kept", r["kept"], "steps", r["steps"], "ch %.2e"%r["charged"], {k:(round(v,3) if v is not None else None) for k,v in fr.items()}, "%.0fs"%(time.time()-t), flush=True)
