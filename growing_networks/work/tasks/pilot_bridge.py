import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import bridge, fastnet
import t009_bridge_cost as T
D=T.data()
for rate in (0.003,0.01):
    net=fastnet.Net(bridge.N_IN,[32,32],len(bridge.VALUES),np.random.default_rng(100),0.5)
    for r in T.RUNGS:
        t=time.time()
        st,_=fastnet.train(net,D[r]["xt"],D[r]["yt"],rate,T.CAP[r],opt="adam",check_every=50)
        print("carried rate",rate,r,st,round(float(net.ok(D[r]["xh"],D[r]["yh"]).mean()),3),round(time.time()-t),"s",flush=True)
    for r in ("B2","B3"):
        net=fastnet.Net(bridge.N_IN,[32,32],len(bridge.VALUES),np.random.default_rng(1100),0.5)
        t=time.time()
        st,_=fastnet.train(net,D[r]["xt"],D[r]["yt"],rate,T.CAP[r],opt="adam",check_every=50)
        print("scratch rate",rate,r,st,round(time.time()-t),"s",flush=True)
