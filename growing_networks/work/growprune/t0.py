import time
from gp import *
for nm,P,Q in [("orig",ORIG,PRUNE_ORIG),("rand",ORIG_RANDOM,PRUNE_ORIG)]:
  for tn,t in [("same",tasks.SAME),("parity3",PARITY3)]:
    t0=time.time(); r=run(t,900,P,Q); print(nm,tn,r,round(time.time()-t0,1))
