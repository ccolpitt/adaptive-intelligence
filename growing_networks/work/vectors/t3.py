import time, sys
import numpy as np
from vrun import *
seeds=range(0,5)
for name,cap in [("random",12),("random",8),("struct",8)]:
  for wiring in ["inputs","all","vec"]:
    t0=time.time(); R=[]
    for s in seeds:
        if name=="random":
            n=5; Y=random_tables(n,32,np.random.default_rng(10_000+s))
        else:
            n=6; Y,_=structured_tasks(np.random.default_rng(10_000+s))
        r,net=run_sequence(s,Y,n,wiring,"freeze",hmax=cap,max_steps=1000)
        sn=r['snaps'][32]; R.append((sn['hidden'],sn['learned_when_taught'],sn['kept'],sn['compute'],sn['memory']))
    R=np.array(R,float)
    print(name,cap,wiring,"hidden",np.median(R[:,0]),"learned",R[:,1].mean(),"kept",R[:,2].mean(),"compute %.2e"%np.median(R[:,3]),"mem",np.median(R[:,4]),f"{time.time()-t0:.0f}s")
