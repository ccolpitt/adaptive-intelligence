import sys, time
sys.dont_write_bytecode=True
import numpy as np
sys.path.insert(0, __file__.rsplit("/",1)[0])
from att import *
rows = all_rows(KINDS); ids,y = make_windows(rows,4); cls=sorted(set(y.tolist()))
for name,kw,h,lr in [("win4",dict(heads=0,win=True),24,0.06),("att2",dict(heads=2,dk=2),8,0.03),("att3",dict(heads=3,dk=2),8,0.03),("att3b",dict(heads=3,dk=2),8,0.06),("att3_24",dict(heads=3,dk=2),24,0.03),("att3_24b",dict(heads=3,dk=2),24,0.06)]:
    out=[]
    for seed in range(3):
        net=Net(h,4,np.random.default_rng(9100+seed),cls,4,**kw)
        t=time.time(); s=net.train(ids,y,3000,lr); out.append((s,"%.1e"%net.compute if s else None, round(net.acc(ids,y),3), round(time.time()-t,1)))
    print(name,out,flush=True)
