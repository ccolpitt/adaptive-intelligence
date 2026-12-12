import numpy as np
from share4 import *
x=REP.inputs(PAR4)
for rate in (0.5,0.2):
  for s in range(2):
    rng=np.random.default_rng(s); net=fresh(4,1,rng)
    log=[]
    for chunk in range(8):
        st=train(net,{0:PAR4},rng,max_steps=600,rate=rate,window=int(50/rate),max_hidden=6)
        y=masked_y(net,x,{0:PAR4}); e,g=grad_norm(net,x,y)
        log.append((net.n_hidden,round(e,3),round(g,4),score_col(net,PAR4,0)))
        if st is not None: break
    print(rate,s,log,flush=True)
