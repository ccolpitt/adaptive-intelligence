import time
from r3lib import *
P4=boolean_task("parity4",4,lambda a,b,c,d:(a+b+c+d)%2==1)
x=REP.inputs(P4); y=REP.targets(P4)
def run(seed,patience,total=6000,scale=0.3,which="all"):
    rng=np.random.default_rng(seed); net=fresh(4,1,rng)
    for _ in range(2): add_connected_node(net,rng,scale=scale)
    st=Stepper("sgd",0.5); last=0; nres=0
    for step in range(1,total+1):
        e,gw,gb=fwd_bwd(net,x,y,"ce"); out=net._act[:,-1]
        if ((out>0)==(y[:,0]>0)).all(): return step-1,nres
        st.step(net,gw,gb)
        if step-last>=patience:
            hs=net.hidden_ids
            pick=hs if which=="all" else [hs[int(rng.integers(len(hs)))]]
            for h in pick:
                j=net.index(h)
                for s in range(net.n_nodes):
                    if net.exists[s,j]: net.weight[s,j]=rng.normal(0,scale)
                net.bias[j]=0
                o=net.index(net.output_ids[0]); net.weight[j,o]=rng.normal(0,scale)
            last=step; nres+=1
    return None,nres
for which in ("all","one"):
  for pat in (400,800,1500):
    t0=time.time(); r=[run(200+s,pat,which=which) for s in range(20)]
    ok=[a for a,_ in r if a is not None]
    print(which,pat,len(ok),"/20 median steps",np.median(ok),"mean restarts",np.mean([n for _,n in r]),f"{time.time()-t0:.0f}s",flush=True)
