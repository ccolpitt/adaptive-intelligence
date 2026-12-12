import time,sys
from r3grow import *
n=5
for frac in (0.0,0.01):
  for seed in (1,2,3):
    t0=time.time()
    r,net=run_many("freeze_read",seed,n_in=n,n_skills=32,marks=(1,2,4,8,16,32),dep_frac=frac)
    print(n,"frac",frac,seed,{k:(v['hidden'],round(v['kept_mean'],3)) for k,v in r['curve'].items()},"mast",r['mastered_each'],"work %.2e"%r['work'],f"{time.time()-t0:.0f}s",flush=True)
