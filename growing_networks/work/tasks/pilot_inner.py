import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from itertools import product
from common import *
import fastnet
OPS={0:lambda x,y:x+y,1:lambda x,y:x-y,2:lambda x,y:x*y}
X=[];Y=[]
for a,o,b in product(range(3),range(3),range(3)):
    v=OPS[o](a,b); X.append([1.0*(a==i) for i in range(3)]+[1.0*(o==i) for i in range(3)]+[1.0*(b==i) for i in range(3)])
    Y.append([1.0 if v==k else -1.0 for k in range(-2,5)])
X=np.array(X);Y=np.array(Y)
for h in (6,8,10,12,16):
    res=[]
    for s in range(100,104):
        net=fastnet.Net(9,[h],7,np.random.default_rng(s),0.5,acts=["in","tanh","tanh"])
        st,_=fastnet.train(net,X,Y,0.02,20000,opt="adam",check_every=50)
        res.append(st)
    print("inner h",h,res,flush=True)
