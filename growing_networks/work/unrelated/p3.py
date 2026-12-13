import time
from ur import *
fam,n=sys.argv[1],int(sys.argv[2])
ts=family(fam,n); cfg=sep_cfg(fam,ts)
for N in (16,32,48,64):
  for lr in (0.03,0.1):
    t0=time.time(); r=teach_sequence(ts,N,100,lr=lr)
    print(fam,n,N,lr,r["all_ok"],f"{r['compute']:.2e}",[s["steps"] for s in r["stages"]],f"{time.time()-t0:.0f}s",flush=True)
sep=[alone(t,cfg[t['name']][0],100,lr=cfg[t['name']][1]) for t in ts]
print("sep",f"{sum(r['compute'] for r in sep):.2e}",[r["steps"] for r in sep])
