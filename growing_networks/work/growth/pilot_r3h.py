import time,sys
from pilot_r3f import *
def jg(seed,mode="ce",rate=0.5,maxs=6000,window=100,max_hidden=6):
    rng=np.random.default_rng(seed); net=fresh(3,4,rng); led=Ledger()
    r=learn(net,{i:t for i,t in enumerate(SEQ)},[0,1,2,3],rng,led,mode=mode,rate=rate,max_steps=maxs,grow=True,x=x,Y=Y,max_hidden=max_hidden,window=window)
    return r,led.work,net.n_hidden
for mode,w in (("sq",100),("ce",100),("ce",300)):
    t0=time.time(); r=[jg(400+s,mode,window=w) for s in range(20)]
    ok=[(a,b,c) for a,b,c in r if a is not None]
    print("joint growth",mode,"window",w,len(ok),"/20 hidden",np.bincount([c for _,_,c in ok]).tolist(),"median work %.2e"%np.median([b for _,b,_ in ok]) if ok else "",f"{time.time()-t0:.0f}s",flush=True)
