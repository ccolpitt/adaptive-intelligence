import time
from gr022_cheap_sharing import *
for name,kw in {"restart adam .02 x600":dict(rethink_mode="restart"),"restart x600 tries2":dict(rethink_mode="restart",rethink_tries=2)}.items():
    t0=time.time(); out=[]
    for s in range(4100,4108):
        r,net=run_many("freeze_rethink",s,n_in=3,n_skills=4,marks=(1,2,3,4),nums=order_for(s),max_hidden=12,**kw)
        out.append((r['hidden'],r['all_kept'],r['rethinks'],r['rethink_wins'],int(r['work']/1000)))
    print(name,out,f"{time.time()-t0:.0f}s",flush=True)
