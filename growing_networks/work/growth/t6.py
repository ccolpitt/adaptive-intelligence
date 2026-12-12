import time
from gr022_cheap_sharing import *
for name,kw in {"adam.02 x3000":dict(rethink_steps=3000),"adam.05 x3000":dict(rethink_steps=3000,rethink_rate=0.05),"sgd.5 x3000":dict(rethink_steps=3000,rethink_rule="sgd",rethink_rate=0.5),"sgd.2 x3000":dict(rethink_steps=3000,rethink_rule="sgd",rethink_rate=0.2)}.items():
    t0=time.time(); out=[]
    for s in range(4100,4106):
        r,net=run_many("freeze_rethink",s,n_in=3,n_skills=4,marks=(1,2,3,4),nums=order_for(s),max_hidden=12,**kw)
        out.append((r['hidden'],r['all_kept'],r['rethinks'],r['rethink_wins'],int(r['work']/1000)))
    print(name,out,f"{time.time()-t0:.0f}s",flush=True)
