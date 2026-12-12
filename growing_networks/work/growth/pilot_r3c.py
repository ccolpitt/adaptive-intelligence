import time
from r3lib import *
P4=boolean_task("parity4",4,lambda a,b,c,d:(a+b+c+d)%2==1)
for scale in (0.3,1.0):
 for rate in (0.2,0.5,1.0):
  for ms in (20000,):
    ok=[];st=[];t0=time.time()
    for s in range(20):
        rng=np.random.default_rng(100+s); net=fresh(4,1,rng)
        for _ in range(2): add_connected_node(net,rng,scale=scale)
        r=fixed_train(net,REP.inputs(P4),REP.targets(P4),"ce","sgd",rate,max_steps=ms)
        ok.append(r is not None); st.append(r)
    print("parity4 hid2 ce-sgd scale",scale,"rate",rate,sum(ok),"/20 median",np.median([v for v in st if v is not None]) if any(ok) else None,f"{time.time()-t0:.0f}s",flush=True)
