import numpy as np
from share import *
import share
seq=SEQ4
rng=np.random.default_rng(0); net=fresh(3,4,rng)
for i,t in enumerate(seq):
    old={j:seq[j] for j in range(i)}
    if i>0:
        dep=dependence_silence(net,old); freeze_into(net,[n for n,v in dep.items() if v>0])
    for k in range(6):
        st=train(net,{i:t},rng,max_hidden=6,on_stall=True)
        print(i,k,st,net.n_hidden,score_col(net,t,i),flush=True)
        if not isinstance(st,tuple): break
        add_node(net,REP.inputs(t),{i:t},rng)
