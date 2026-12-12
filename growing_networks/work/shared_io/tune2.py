import sys, time, numpy as np, torch
sys.path.insert(0,'.')
import sio
nt=sys.argv[1]; tasks = sio.TASKS8 if nt=='8' else sio.TASKS16
X,Y,tid,w = sio.pack(tasks)
for H in [3,4,6,8,12,16,24]:
  for arm in ['sep','inputs','gate','gates','vector']:
      res=[]
      for s in range(100,104):
        net=sio.Net(arm,len(tasks),s,hid=H)
        r=sio.train(net,X,Y,tid,w,lr=0.1,max_steps=3000)
        res.append((int(r['steps']),int((r['acc']==1).sum())))
      print(nt,'H',H,arm,'learned',[x[1] for x in res],'steps',[x[0] for x in res],flush=True)
