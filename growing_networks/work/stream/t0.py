import numpy as np, time
from sl8 import *
rows = all_rows(KINDS)
print(rows.shape)
# gradient check
rng=np.random.default_rng(0)
S=rows[::9]
net=Net(3,3,rng,classes_of(rows),K=3,rec="full",win=2)
def loss(net,S):
    lg=net.logits_all(S); lg=lg-lg.max(2,keepdims=True); lp=lg-np.log(np.exp(lg).sum(2,keepdims=True))
    Y=S[:,1:]; tot=0
    for t in range(Y.shape[1]):
        ok=Y[:,t]!=PAD
        tot-=lp[t][np.nonzero(ok)[0],net.cmap[Y[ok,t]]].sum()
    return tot/len(S)
# use train with lr tiny to extract gradient: do finite diff on first step displacement via Adam is messy; replicate by comparing loss decrease direction
import copy
l0=loss(net,S)
n2=copy.deepcopy(net); n2.train(S,5,lr=1e-3,stop=None)
print(l0,loss(n2,S))
# finite diff check of Wh
eps=1e-5
from sl8 import *
for name,idx in [("Wh",(0,1)),("Wj",(1,2,0)),("W0",(1,2)),("E",(3,1))]:
    p=getattr(net,name); 
    a=p[idx]; p[idx]=a+eps; lp_=loss(net,S); p[idx]=a-eps; lm=loss(net,S); p[idx]=a
    print(name,(lp_-lm)/(2*eps))
print("sign check")
import copy
rng=np.random.default_rng(1)
net=Net(3,3,rng,classes_of(rows),K=3,rec="full",win=2)
bad=0;tot=0
base=copy.deepcopy(net)
n2=copy.deepcopy(net); n2.train(S,1,lr=1e-3,stop=None)
for name in ["Wh","Wj","W0","E","Wo","b"]:
    p=getattr(base,name); q=getattr(n2,name)
    for _ in range(12):
        idx=tuple(rng.integers(0,s) for s in p.shape)
        if name=="Wj" and base.Mj[idx[0],idx[2]]==0: continue
        a=p[idx]; p[idx]=a+eps; lp_=loss(base,S); p[idx]=a-eps; lm=loss(base,S); p[idx]=a
        g=(lp_-lm)/(2*eps)
        if abs(g)<1e-6: continue
        tot+=1
        if np.sign(q[idx]-p[idx])!=-np.sign(g): bad+=1; print("bad",name,idx,g,q[idx]-p[idx])
print(bad,tot)
# timing
for rec,win in [(None,0),("own",0),("full",0),(None,4)]:
    net=Net(8,4,np.random.default_rng(0),classes_of(rows),K=4,rec=rec,win=win)
    t=time.time(); s=net.train(rows,300,lr=0.03,stop=None); print(rec,win,time.time()-t)
