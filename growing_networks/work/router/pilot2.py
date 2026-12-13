import time, numpy as np, itertools
from rlib import *
rng=np.random.default_rng(0)
cands=[]
for k in range(8):
    cands.append((f"pbit{k}", pm(((A*B)>>k)&1==1)))
for m,k in [(3,0),(4,1),(5,1),(7,0),(7,2),(7,3),(5,2)]:
    cands.append((f"sum%{m}>={k}", pm(((A+B)%m)>=k)))
for m,k in [(3,1),(5,2),(7,3),(6,3)]:
    cands.append((f"prod%{m}>={k}", pm(((A*B)%m)>=k)))
for S in [(0,1,2,3,4,5),(0,1,2,3,4,5,6),tuple(range(8)),(0,2,3,4,6,7)]:
    cands.append((f"par{S}", pm(BITS[:,list(S)].sum(1)%2==1)))
Y=torch.stack([torch.tensor(c[1]) for c in cands])
t0=time.time()
r=separate_search(Y,1,sizes=(2,4,6,8,10,12,16,24,32),acts=("tanh","relu"),lrs=(0.03,0.1),restarts=2,max_steps=2500)
print(time.time()-t0)
for (n,_),h,k in zip(cands,r["hidden"],r["kept"]): print(n,h,k)
