import time
from r3lib import *
P4=boolean_task("parity4",4,lambda a,b,c,d:(a+b+c+d)%2==1)
for hid in (1,2,3,4):
  for arm in ("sq-sgd","ce-sgd","ce-adam"):
    mode,rule,rate={"sq-sgd":("sq","sgd",0.5),"ce-sgd":("ce","sgd",0.5),"ce-adam":("ce","adam",0.05)}[arm]
    ok=[];st=[];t0=time.time()
    for s in range(10):
        rng=np.random.default_rng(s); net=fresh(4,1,rng)
        for _ in range(hid): add_connected_node(net,rng,scale=0.3)
        r=fixed_train(net,REP.inputs(P4),REP.targets(P4),mode,rule,rate,max_steps=6000)
        ok.append(r is not None); st.append(r)
    print("parity4 hid",hid,arm,sum(ok),"/10 median",np.median([v for v in st if v is not None]) if any(ok) else None,f"{time.time()-t0:.0f}s",flush=True)
