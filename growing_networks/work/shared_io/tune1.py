import sys, time, numpy as np, torch
sys.path.insert(0,'.')
import sio
tasks = sio.TASKS8 if sys.argv[1]=='8' else sio.TASKS16
X,Y,tid,w = sio.pack(tasks)
for arm in ['sep','inputs','gate','gates','vector']:
  for th in ([0.0] if arm in('sep','inputs') else [0.0,-1.0]):
    for lr in [0.03,0.1]:
      res=[]; t0=time.time()
      for s in range(100,104):
        net=sio.Net(arm,len(tasks),s,theta0=th,hid=int(sys.argv[2]))
        r=sio.train(net,X,Y,tid,w,lr=lr,max_steps=3000)
        a,_=sio.evaluate(net,X,Y,tid,hard=False); ah,_=sio.evaluate(net,X,Y,tid,hard=True)
        res.append((r['steps'],int((a==1).sum()),int((ah==1).sum()),r['compute']/1e6,sio.firing_share(net,tid).mean()))
      print(arm,th,lr,[tuple(round(float(v),2) for v in x) for x in res],round(time.time()-t0,1),flush=True)
