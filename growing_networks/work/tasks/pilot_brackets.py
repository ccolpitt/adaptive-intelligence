"""Round-two pilot (seeds 100-102, not registered): brackets, plain descent, other step sizes and longer."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import *
import ladder_v1 as L
from t005_ladder_difficulty import Rep
import fastnet
task=L.BRACKETS; rep=Rep(task,"one_hot"); x,y=rep.inputs(task),rep.targets(task)
cfgs=[("gd",r,h) for r in (0.1,0.5,2.0) for h in (32,)]+[("adam",r,h) for r in (0.003,0.01) for h in (32,)]
STEPS=int(sys.argv[1])
for opt,r,h in cfgs:
    for s in (100,101):
        net=fastnet.Net(rep.width,[h],task.n_outputs,np.random.default_rng(s),0.5)
        t=time.time()
        st,hist=fastnet.train(net,x,y,r,STEPS,opt=opt,check_every=50,log_every=STEPS//4)
        print(opt,r,h,s,"mastered at",st,"share right",round(float(net.predict_sign_ok(x,y).mean()),3),"hist",[(a,round(b,3),round(c,3)) for a,b,c in hist],round(time.time()-t),"s",flush=True)
