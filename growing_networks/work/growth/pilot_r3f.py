import time,sys
from r3grow import *
from ma2 import SAME_AB,SAME_BC,SAME_AC,PARITY3
SEQ=[SAME_AB,SAME_BC,SAME_AC,PARITY3]
x=REP.inputs(SEQ[0]); Y=np.stack([REP.targets(t)[:,0] for t in SEQ],1)
def joint(seed,hid,mode="ce",rate=0.5,scale=0.3,maxs=6000,rule="sgd"):
    rng=np.random.default_rng(seed); net=fresh(3,4,rng)
    for _ in range(hid): add_connected_node(net,rng,scale=scale)
    led=Ledger()
    r=learn(net,{i:t for i,t in enumerate(SEQ)},[0,1,2,3],rng,led,mode=mode,rule=rule,rate=rate,max_steps=maxs,grow=False,x=x,Y=Y)
    return r,led.work,net.n_connections
if __name__=="__main__":
    for hid in (3,):
      for mode,rule,rate in (("sq","sgd",0.5),("ce","sgd",0.5),("ce","sgd",0.2),("ce","adam",0.02)):
        t0=time.time(); r=[joint(300+s,hid,mode,rate,rule=rule) for s in range(20)]
        ok=[a for a,_,_ in r if a is not None]
        print("hid",hid,mode,rule,rate,len(ok),"/20 median steps",np.median(ok) if ok else None,"median work %.2e"%np.median([w for a,w,_ in r if a is not None]) if ok else "",f"{time.time()-t0:.0f}s",flush=True)
