import sys, time
sys.path.insert(0, 'growing_networks/work/tasks')
from numtasks import *
t0=time.time()
for rep in REPS.values():
  for h in (8,16):
    for rate in (1.0,3.0):
      res=[]
      for seed in (100,101):
        rng=np.random.default_rng(seed)
        net=make_net(n_in(rep),h,rng,0.5)
        res.append(train(net,EQUAL,rep,rate,8000,check_every=10))
      print(rep.name,h,rate,res,round(time.time()-t0),flush=True)
