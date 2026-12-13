import time, numpy as np
from sl import *
for task,nmax in [("add",4),("less",8),("equal",8),("succ",8)]:
    for chan in ("num","sym"):
        r=[]
        for seed in range(100,104):
            X,y=task_data(task,chan,nmax)
            t=time.time(); net,s,sc=min_size(X,y,seed)
            r.append((net.h if net else None, s, round(time.time()-t,1)))
        print(task,chan,r,flush=True)
