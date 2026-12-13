import sys, time
from ccopy import *
tasks = fam("nested", 4)
for lr, n0, win in [(0.01,0,4),(0.03,0,4),(0.01,4,4),(0.003,0,4)]:
    t0=time.time(); r = learn_copy(tasks, "all", 100, dict(lr=lr, n0=n0, window=win, max_steps=1500))
    print(lr, n0, win, r["all_ok"], f"{r['compute']:.3e}", r["memory"], [(s['task'], s['steps'], s['n_new']) for s in r['stages']], round(time.time()-t0,1), flush=True)
