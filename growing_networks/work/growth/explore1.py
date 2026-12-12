import sys; sys.path.insert(0,'.')
import numpy as np
from growing_networks.core import evaluator, representations as R, tasks as T
from growing_networks.core.network import *
REP=R.SIGNED
def traj(task,rate,h,seed,steps=1000,scale=0.1):
    rng=np.random.default_rng(seed)
    net=Network(task.n_inputs,1,output_squash='tanh'); connect_inputs_to_outputs(net,rng)
    for _ in range(h): add_connected_node(net,rng,scale=scale)
    x,y=REP.inputs(task),REP.targets(task)
    out=[]
    for s in range(1,steps+1):
        e=net.gradient_step(x,y,rate)
        if s in (50,100,200,400,800):
            _,gw,gb=net.error_and_slopes(x,y)
            gn=float(np.sqrt((gw**2).sum()+(gb**2).sum()))
            out.append((s,round(e,4),round(gn,5),evaluator.score(net,task,REP)['mastered']))
    return out
for t in (T.AND,T.SAME):
  for h in (0,1):
    for rate in (0.5,0.05,0.01):
      print(t.name,h,rate,traj(t,rate,h,0))
