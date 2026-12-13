import sys,time
from data import *; from bnet import *
for name in ["calc","B1","B3"]:
    t=task(name)
    for N in [8,32]:
      for gated in [0,1]:
        for lr in [0.01,0.03]:
            res=[]
            t0=time.time()
            for s in range(2):
                n1,n2=split(N)
                net=Net(t["D"],t["nout"],n1,n2,t["gate"] if gated else None,seed=s)
                res.append(fit(net,t["x"],t["y"],lr=lr,max_steps=3000))
            print(name,N,"gate",gated,"lr",lr,res,round(time.time()-t0,1),flush=True)
