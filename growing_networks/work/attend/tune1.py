import sys, time, json, itertools
sys.dont_write_bytecode=True
import numpy as np
sys.path.insert(0, __file__.rsplit("/",1)[0])
from att import *
rows = all_rows(KINDS); ids,y = make_windows(rows,4); cls=sorted(set(y.tolist()))
res=[]
for H,dk,h,lr,qs,lag in itertools.product([3,4],[2,4],[8,16,24],[0.03,0.05],[0.5,1.0],["lin","onehot"]):
    out=[]
    for seed in range(3):
        net=Net(h,4,np.random.default_rng(9100+seed),cls,4,heads=H,dk=dk,qscale=qs,lag=lag)
        s=net.train(ids,y,2500,lr); out.append((s,net.compute if s else None))
    ok=sum(o[0] is not None for o in out)
    med=float(np.median([o[1] for o in out if o[1]])) if ok else None
    res.append(dict(H=H,dk=dk,h=h,lr=lr,qs=qs,lag=lag,ok=ok,med=med))
    print(res[-1],flush=True)
json.dump(res,open("tune1_results.json","w"))
