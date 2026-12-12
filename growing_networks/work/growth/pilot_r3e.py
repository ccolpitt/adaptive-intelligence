import time,sys
from r3lib import *
P4=boolean_task("parity4",4,lambda a,b,c,d:(a+b+c+d)%2==1)
x=REP.inputs(P4); y=REP.targets(P4)
def run(seed,scale=0.3,rate=0.5,maxs=3000,hid=2,every=50,mode="dead",diag=False):
    rng=np.random.default_rng(seed); net=fresh(4,1,rng)
    for _ in range(hid): add_connected_node(net,rng,scale=scale)
    st=Stepper("sgd",rate); nres=0
    for step in range(1,maxs+1):
        e,gw,gb=fwd_bwd(net,x,y,"ce")
        out=net._act[:,-1]
        if ((out>0)==(y[:,0]>0)).all(): return step-1,nres
        st.step(net,gw,gb)
        if mode!="none" and step%every==0 and step>=100:
            act=net._act; hs=net.hidden_ids; bad=[]
            for n in hs:
                a=act[:,net.index(n)]
                if a.std()<0.1: bad.append(n)       # dead or constant
            for i in range(len(hs)):
                for k in range(i+1,len(hs)):
                    a=act[:,net.index(hs[i])];b=act[:,net.index(hs[k])]
                    if a.std()>1e-6 and b.std()>1e-6 and abs(np.corrcoef(a,b)[0,1])>0.97 and mode=="dead+dup": bad.append(hs[k])
            for h in set(bad):
                j=net.index(h)
                for s in range(net.n_nodes):
                    if net.exists[s,j]: net.weight[s,j]=rng.normal(0,scale)
                net.bias[j]=0; nres+=1
    return None,nres
if __name__=="__main__":
    for name,kw in {"none":dict(mode="none"),"dead":dict(mode="dead"),"dead+dup":dict(mode="dead+dup"),"dead+dup s1":dict(mode="dead+dup",scale=1.0),"dead+dup every25":dict(mode="dead+dup",every=25)}.items():
        t0=time.time(); r=[run(200+s,**kw) for s in range(20)]
        print(name,sum(v[0] is not None for v in r),"/20 median",np.median([v[0] for v in r if v[0] is not None]),"restarts",sum(v[1] for v in r),f"{time.time()-t0:.0f}s",flush=True)
