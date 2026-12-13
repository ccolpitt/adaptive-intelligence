import time, numpy as np, torch
from sounds import *
setup(0)
rng=np.random.default_rng(1)
t=time.time()
for r in RUNGS:
    Xw,y=rung_data(r,400,rng); X=features(Xw)
    Xw2,y2=rung_data(r,1000,rng); X2=features(Xw2)
    net=MLP(); fit(net,X,y.astype(np.float32),500,0,bce)
    acc=((predict(net,X2).squeeze(-1)>0).numpy()==y2).mean()
    print(r,acc, X.min(),X.max(), time.time()-t,flush=True)
X,c=count_data(2000,rng); X2,c2=count_data(1000,rng)
net=Reader(1); t=time.time()
fit(net,X,c.astype(np.float32),1500,0,mse1)
p=np.rint(predict(net,X2).squeeze(-1).numpy())
print('count',(p==c2).mean(),time.time()-t)
