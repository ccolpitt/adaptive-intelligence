import numpy as np, sys
from share import *
x=REP.inputs(SEQ4[0])
rows=[]
for k,cap in ((2,1),(3,2),(4,3)):   # skill k stalls with `cap` nodes
    for s in range(12):
        rng=np.random.default_rng(s); net=fresh(3,4,rng)
        for i in range(k-1): train(net,{i:SEQ4[i]},rng,max_hidden=cap)
        act={j:SEQ4[j] for j in range(k)}
        marks={}
        ok=None
        for step in range(1,12001):
            if all_mastered(net,act): ok=step; break
            y=masked_y(net,x,act); e,g=grad_norm(net,x,y)
            if step in (500,1000,2000,3000,4000): marks[step]=round(e,4)
            net.gradient_step(x,y,0.2)
        rows.append((k,cap,s,ok,marks))
        print(k,cap,s,ok,marks,flush=True)
