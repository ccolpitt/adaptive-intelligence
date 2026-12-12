import sys, json, time
from r3lib import *
from share import ROOT
YARD = json.load(open(ROOT / "growing_networks/work/tasks/smallest_networks_summary.json"))["n"]["3"]
ONE = sorted(int(k) for k, v in YARD.items() if v["hidden"] == 1)
FUNCS = [int(x) for x in np.random.default_rng(19).choice(ONE, 12, replace=False)]
ARMS = {"sq-sgd":("sq","sgd",0.5),"ce-sgd":("ce","sgd",0.5),"sq-adam":("sq","adam",0.05),"ce-adam":("ce","adam",0.05),"sq-rms":("sq","rms",0.02)}
def run(arm,num,seed,hid=1,n=3):
    f=tasks.boolean_function(n,num); rng=np.random.default_rng(seed)
    net=fresh(n,1,rng)
    for _ in range(hid): add_connected_node(net,rng,scale=0.3)
    mode,rule,rate=ARMS[arm]
    x=REP.inputs(f); y=REP.targets(f)
    return fixed_train(net,x,y,mode,rule,rate,max_steps=3000)
if __name__=="__main__":
    for arm in ARMS:
        t0=time.time(); res=[]
        for num in FUNCS:
            res.append([run(arm,num,s) for s in range(10)])
        m=[np.mean([r is not None for r in rr]) for rr in res]
        print(arm,"mastered",np.round(m,1).tolist(),"mean",round(np.mean(m),2),"median steps",np.median([r for rr in res for r in rr if r is not None]),f"{time.time()-t0:.0f}s",flush=True)
