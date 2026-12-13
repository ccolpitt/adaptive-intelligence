import time, sys
from pnet import *
print("gradcheck (max abs diff finite-diff, torch-vs-exact):", gradient_check())
for k,V in [(2,2),(4,2),(8,2),(4,3)]:
    t=pointer_task(k,V); print(k,V,len(t['x']))
    for arm,kw in [("add",lambda H:dict(na=H)),("gate",lambda H:dict(ng=H,gate_cols=t['gate'])),("prod",lambda H:dict(np_=H)),("prodq",lambda H:dict(np_=H,gate_cols=t['gate'],restricted=True))]:
        for H in [1,2,4,8]:
            t0=time.time(); res=[]
            for s in range(3):
                n=Net(t['D'],t['nout'],seed=s,**kw(H)); st,ok=fit(n,t['x'],t['y'],max_steps=3000); res.append((st,ok))
            print(k,V,arm,H,res,n.connections(),round(time.time()-t0,1),flush=True)
