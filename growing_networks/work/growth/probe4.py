import numpy as np, sys
from share import *
act = {j:t for j,t in enumerate(SEQ4)}
for rate in (0.5,0.2):
  res=[]
  for s in range(10):
    rng=np.random.default_rng(s); net=fresh(3,4,rng)
    for i in range(3): train(net,{i:SEQ4[i]},rng,max_hidden=3)
    h=net.n_hidden
    st=train(net,act,rng,grow=False,max_steps=4000,rate=rate)
    res.append((h,st))
  print(rate,res,flush=True)
