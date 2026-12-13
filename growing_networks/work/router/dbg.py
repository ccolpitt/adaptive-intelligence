from rlib import *
from tasks2 import make_tasks2
import sys
T=make_tasks2(); Y=T["Y"]
net=Shared(24,48,"tanh",5,use_G=True)
o=train_shared(net,Y,lr=0.03,lam=float(sys.argv[1]),warm=300,ramp=500,max_steps=3000,stop_when_all=False,log=250)
