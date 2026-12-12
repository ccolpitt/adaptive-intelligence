import sys,time,numpy as np,torch; sys.path.insert(0,'.')
import sio, e3_sequential as e3
tasks=sio.TASKS8; X,Y,tid,w=sio.pack(tasks)
for arm in ['hgate','hgates']:
  for th in [0.0,-1.0]:
    for H in [8,12]:
      res=[]
      for s in range(100,104):
        net=sio.Net(arm,8,s,hid=H,theta0=th); r=sio.train(net,X,Y,tid,w,lr=0.1,max_steps=1000)
        res.append((int((r['acc']==1).sum()),r['steps'],round(float(sio.firing_share(net,None).mean()),2)))
      print('joint',arm,th,H,res,flush=True)
# sequential, no freeze
for arm in ['hgate','hgates']:
  for th in [0.0,-1.0]:
    out=[]
    for s in range(100,104):
      tasks=sio.TASKS8; rng=np.random.default_rng(s); order=[tasks[i] for i in rng.permutation(8)]
      net=sio.Net(arm,8,s,hid=12,theta0=th); ok=0
      for t in order:
        slot=[x.name for x in tasks].index(t.name); Xt,Yt,_,wt=sio.pack([t]); ti=torch.full((len(Yt),),slot,dtype=torch.long)
        r=sio.train(net,Xt,Yt,ti,wt,lr=0.1,max_steps=600); ok+=int(r['acc'][slot]==1)
      Xa,Ya,ta,_=sio.pack(tasks); acc,_=sio.evaluate(net,Xa,Ya,ta,hard=True)
      out.append((ok,int((acc==1).sum()),round(float(sio.firing_share(net,None).mean()),2)))
    print('seq none',arm,th,out,flush=True)
