import time,sys
from r3grow import *
n=int(sys.argv[1])
for arm in ("apart","freeze_read"):
  for seed in (1,2):
    t0=time.time()
    r,net=run_many(arm,seed,n_in=n,n_skills=32,marks=(1,2,4,8,16,32))
    print(n,arm,seed,{k:(v['hidden'],round(v['kept_mean'],3)) for k,v in r['curve'].items()},"mast",r['mastered_each'],"work %.2e"%r['work'],f"{time.time()-t0:.0f}s",flush=True)
