import numpy as np
from share import *
seq=SEQ4[:3]
res=[]
for s in range(10):
    r,net=run_sequence("cap2_rethink",s,seq=seq)
    res.append((r['mastered_each'],r['hidden'],r['all_kept']))
print(res)
print("ok",sum(r[0] for r in res),"/10")
