import numpy as np, sys
from share import *
act = {j:t for j,t in enumerate(SEQ4)}
def fixed_net(h, seed, scale, dense=True):
    rng=np.random.default_rng(seed); net=fresh(3,4,rng)
    for _ in range(h):
        n=net.add_node()
        for s in net.input_ids+[x for x in net.hidden_ids if x!=n]:
            net.add_connection(s,n,float(rng.normal(0,scale)))
        for d in net.output_ids: net.add_connection(n,d,float(rng.normal(0,scale)))
    return net
for h in (3,4,5):
  for scale in (0.3,1.0):
    ok=0; steps=[]
    for s in range(10):
        net=fixed_net(h,s,scale)
        st=train(net,act,np.random.default_rng(s),grow=False,max_steps=5000, rate=0.5)
        ok+= st is not None
        if st: steps.append(st)
    print(h,scale,ok,"/10", np.median(steps) if steps else None, flush=True)
