import time
from r3grow import *
for n in (4,):
    for N in (8,16,32):
        t0=time.time(); r,net=run_joint(1,n_in=n,n_skills=N)
        print("joint",n,N,{k:v for k,v in r.items()},f"{time.time()-t0:.0f}s",flush=True)
    t0=time.time(); r,net=run_many("freeze_rethink",1,n_in=n,n_skills=32)
    print("rethink",n,{k:(v['hidden'],round(v['kept_mean'],3)) for k,v in r['curve'].items()},r['rethinks'],r['rethink_wins'],"work %.2e"%r['work'],f"{time.time()-t0:.0f}s")
