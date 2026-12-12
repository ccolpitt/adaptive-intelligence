import numpy as np, sys
from share import *
act = {j:t for j,t in enumerate(SEQ4)}
for rate in (0.05,0.1,0.2):
  r=[]
  for s in range(6):
    rng=np.random.default_rng(s); net=fresh(3,4,rng)
    st=train(net,act,rng,max_steps=4000,max_hidden=8,rate=rate,window=int(50/rate))
    r.append((st,net.n_hidden))
  print(rate,r,flush=True)
