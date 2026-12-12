import time, sys
import numpy as np
from vrun import *
seeds=range(0,5)
arms=[("none",{}),("freeze",{}),("vec",dict(lam=10)),("vec",dict(lam=100)),("vec",dict(lam=1000)),("vec",dict(lam=10000)),("vec_task",dict(lam=1000,floor=0.2)),("vec_task",dict(lam=1000,floor=0.05))]
for name in ["random","struct"]:
  for prot,kw in arms:
    t0=time.time(); R=[]
    for s in seeds:
        if name=="random":
            n=5; Y=random_tables(n,32,np.random.default_rng(10_000+s))
        else:
            n=6; Y,_=structured_tasks(np.random.default_rng(10_000+s))
        r,net=run_sequence(s,Y,n,"all",prot,**kw)
        out=[]
        for m in (8,16,32):
            sn=r['snaps'][m]; out+= [sn['hidden'],sn['learned_when_taught'],sn['kept'],sn['mean_acc']]
        out.append(r['snaps'][32]['compute'])
        R.append(out)
    R=np.array(R,float).mean(0)
    print(name,prot,kw,"| 8: hid %.1f learned %.1f kept %.1f acc %.2f | 16: %.1f %.1f %.1f %.2f | 32: %.1f %.1f %.1f %.2f | compute %.2e"%tuple(R),f"{time.time()-t0:.0f}s",flush=True)
