import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from curriculum import *
X,Y=inner_data()
for act in ("tanh","identity"):
  for sc in (0.5,0.1):
    for rate in (0.005,0.05):
      for h in (6,10):
        res=[]
        for s in range(100,104):
            net=fastnet.Net(9,[h],7,np.random.default_rng(s),sc,acts=["in","tanh",act])
            st,_=fastnet.train(net,X,Y,rate,6000,opt="adam",check_every=25); res.append(st)
        print(act,sc,rate,h,res,flush=True)
