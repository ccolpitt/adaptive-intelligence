import time
from ul import *
for fam,n in [("c_ops",12),("b_overlap",4),("e_same_pair",4)]:
    ts=family(fam,n)
    for t in ts:
        row=[]
        for N in (8,16,32,48):
            t0=time.time(); r=alone(t,N,1,lr=0.03); row.append((N,r["ok"],r["steps"],f"{r['compute']:.1e}",round(time.time()-t0,1)))
        print(fam,t["name"],row,flush=True)
