import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import *
import ladder_v1 as L
from t005_ladder_difficulty import Rep
import fastnet
task=L.BRACKETS; rep=Rep(task,"one_hot"); x,y=rep.inputs(task),rep.targets(task)
for h in ([8],[12],[16],[24],[32],[64],[8,8],[12,12]):
  for r in (0.01,0.003):
    for s in (100,101):
        net=fastnet.Net(rep.width,h,task.n_outputs,np.random.default_rng(s),0.5)
        t=time.time()
        st,hist=fastnet.train(net,x,y,r,20000,opt="adam",check_every=100)
        print("adam",r,h,s,"mastered at",st,"share",round(float(net.predict_sign_ok(x,y).mean()),3),round(time.time()-t),"s",flush=True)
