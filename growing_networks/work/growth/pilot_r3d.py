import time,sys
from r3lib import *
P4=boolean_task("parity4",4,lambda a,b,c,d:(a+b+c+d)%2==1)
x=REP.inputs(P4); y=REP.targets(P4)
def run(seed,scale=0.3,rate=0.5,decay=0.0,restart=0,maxs=3000,rule="sgd",hid=2):
    rng=np.random.default_rng(seed); net=fresh(4,1,rng)
    for _ in range(hid): add_connected_node(net,rng,scale=scale)
    st=Stepper(rule,rate)
    last=0
    for step in range(1,maxs+1):
        e,gw,gb=fwd_bwd(net,x,y,"ce")
        out=net._act[:,-1]
        if ((out>0)==(y[:,0]>0)).all(): return step-1
        st.step(net,gw,gb)
        if decay: net.change_all(-decay*net.weight,np.zeros_like(net.bias))
        if restart and step-last>=restart:
            # restart the stuck node: the hidden node whose outgoing strength is smallest gets fresh incoming strengths
            hs=net.hidden_ids; o=net.output_ids[0]
            h=min(hs,key=lambda n:abs(net.weight[net.index(n),net.index(o)]))
            j=net.index(h)
            for s in range(net.n_nodes):
                if net.exists[s,j]: net.weight[s,j]=rng.normal(0,scale)
            net.bias[j]=0; last=step
    return None
if __name__=="__main__":
    cfgs={"base":{},"scale1":dict(scale=1.0),"decay":dict(decay=1e-3),"restart300":dict(restart=300),"restart150":dict(restart=150),"rate0.1":dict(rate=0.1,maxs=6000),"hid3":dict(hid=3)}
    for name,kw in cfgs.items():
        t0=time.time(); r=[run(200+s,**kw) for s in range(20)]
        print(name,sum(v is not None for v in r),"/20 median",np.median([v for v in r if v is not None]) if any(v is not None for v in r) else None,f"{time.time()-t0:.0f}s",flush=True)
