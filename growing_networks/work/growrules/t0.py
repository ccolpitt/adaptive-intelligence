import time, sys, copy
from gr import *
import numpy as np
for name,kind in [("calc","p"),("calc","a"),("B1","p"),("B2","p")]:
    for seed in (1,2):
        t=get_task(name,seed,False)
        COST.update(grow=0,remove=0)
        net=GNet(t.D,t.C,kind,t.layers,16,seed)
        t0=time.time(); r,_=grow(net,t,cap_steps=6000); t1=time.time()
        print(name,kind,seed,r,net.nhid(),net.conns(),"%.1fs"%(t1-t0),COST,flush=True)
        if r['fit']:
            n2=remove_neurons(net,t); n3=remove_connections(n2,t)
            print("   after",summary(n3,t),"%.1fs"%(time.time()-t1),COST,flush=True)
