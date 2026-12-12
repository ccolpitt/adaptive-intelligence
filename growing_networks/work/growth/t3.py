import time
from r3grow import *
for arm in ("freeze_read","apart"):
  for n in (4,5):
    for seed in (1,2):
      t0=time.time()
      r,net=run_many(arm,seed,n_in=n,n_skills=32,marks=(1,2,4,8,16,32),dep_frac=0.0)
      print(n,arm,seed,{k:(v['hidden'],round(v['kept_mean'],3)) for k,v in r['curve'].items()},"mast",r['mastered_each'],"work %.2e"%r['work'],f"{time.time()-t0:.0f}s",flush=True)
