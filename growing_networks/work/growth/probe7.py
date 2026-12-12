import numpy as np
from share4 import *
for decay in (0.0,1e-3,3e-3,1e-2):
    r=[]
    for s in range(4):
        rng=np.random.default_rng(s); net=fresh(4,1,rng)
        st=train(net,{0:PAR4},rng,max_steps=4000,decay=decay)
        r.append((st,net.n_hidden))
    act={j:t for j,t in enumerate(SEQ4)}
    r3=[]
    for s in range(4):
        rng=np.random.default_rng(s); net=fresh(3,4,rng)
        st=train(net,act,rng,max_steps=4000,max_hidden=6,decay=decay)
        r3.append((st,net.n_hidden))
    print(decay,"parity4",r,"joint4",r3,flush=True)
