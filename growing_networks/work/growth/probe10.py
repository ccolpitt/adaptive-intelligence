import numpy as np, sys
import share
from share import *
for sel in ((6,60),(24,60)):
    share.SELECT_FIT=sel
    for num in (75,137,22,97,100,214,90,27):
        f=tasks.boolean_function(3,num); r=[]
        for s in range(4):
            rng=np.random.default_rng(s); net=fresh(3,1,rng)
            st=train(net,{0:f},rng,max_steps=3000)
            r.append((st,net.n_hidden))
        print(sel,num,r,flush=True)
