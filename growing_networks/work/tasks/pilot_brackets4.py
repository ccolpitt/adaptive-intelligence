import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import *
import ladder_v1 as L
from t005_ladder_difficulty import Rep
import fastnet
task=L.BRACKETS; rep=Rep(task,"one_hot"); x,y=rep.inputs(task),rep.targets(task)
for h,r in (([64],0.01),([32,32],0.003),([16,16,16],0.003),([24,24],0.003),([16,16],0.003)):
    for s in (100,101):
        net=fastnet.Net(rep.width,h,task.n_outputs,np.random.default_rng(s),0.5)
        t=time.time()
        st,hist=fastnet.train(net,x,y,r,60000,opt="adam",check_every=100,log_every=20000)
        print("adam",r,h,s,"mastered at",st,"share",round(float(net.ok(x,y).mean()),3),[round(c,3) for _,_,c in hist],round(time.time()-t),"s",flush=True)
