import sys,time; sys.path.insert(0,'growing_networks/work/tasks')
from common import *
T={'same':tasks.SAME,'parity3':tasks.boolean_function(3,105),'andor':tasks.AND_THEN_OR}
t0=time.time()
for rep in (SIGNED,ZERO_ONE,DUAL_RAIL):
  for rate in (0.5,1.0,2.0,6.0,12.0,25.0):
    row=[]
    for nm,t in T.items():
      st=[]
      for seed in range(100,105):
        rng=np.random.default_rng(seed)
        net=make_net(t.n_inputs*width_of(rep),1,rng,0.5,rep.output_squash)
        st.append(train(net,t,rep,rate,5000))
      row.append((nm,st))
    print(rep.name,rate,row,flush=True)
print(time.time()-t0)
