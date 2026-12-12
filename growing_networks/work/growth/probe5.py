import numpy as np, sys
from share import *
act = {j:t for j,t in enumerate(SEQ4)}
base=[]
for s in range(20):
    rng=np.random.default_rng(s); net=fresh(3,4,rng)
    for i in range(3): train(net,{i:SEQ4[i]},rng,max_hidden=3)
    base.append((net,rng))
for rate,steps in ((0.1,12000),(0.2,12000),(0.3,12000)):
    res=[]
    for s,(net,rng) in enumerate(base):
        n=net.copy()
        res.append(train(n,act,np.random.default_rng(s),grow=False,max_steps=steps,rate=rate))
    ok=[r for r in res if r]
    print(rate,steps,len(ok),"/20 median",np.median(ok) if ok else None,flush=True)
