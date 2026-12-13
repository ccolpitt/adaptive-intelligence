import time, numpy as np, torch
from sounds import *
setup(0)
rng=np.random.default_rng(1)
t=time.time()
for r in RUNGS:
  for n in (100,400):
    Xw,y=rung_data(r,n,rng); X=features(Xw)
    Xw2,y2=rung_data(r,1000,rng); X2=features(Xw2)
    for name,mk,st in (("mlp",lambda:MLP(),600),("conv",lambda:Reader(1,body=Conv1P(16),hidden=32),600)):
        net=mk(); fit(net,X,y.astype(np.float32),st,0,bce)
        acc=((predict(net,X2).squeeze(-1)>0).numpy()==y2).mean()
        print(r,n,name,acc, round(time.time()-t),flush=True)
