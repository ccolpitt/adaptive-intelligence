import sys,numpy as np,torch; sys.path.insert(0,'.')
import sio, e2_mastery as e2
def fit_ridge(net,slot,Xf,Yf,lam,steps,lr,own,prior):
    tid=torch.full((len(Yf),),slot,dtype=torch.long); w=torch.full((len(Yf),),1.0/len(Yf))
    opt=torch.optim.Adam([net.p[own]],lr=lr)
    for _ in range(steps):
        out,_=net.forward(Xf,tid); loss=sio.bce(out,Yf,w)+lam*((net.p[own][slot]-prior)**2).sum()
        opt.zero_grad(); loss.backward(); g=net.p[own].grad; m=torch.zeros_like(g); m[slot]=1; g.mul_(m); opt.step()
setting='struct'; H=16
for arm in ['gates','vectors','vector']:
  own='G' if arm.startswith('gate') else 'Z'
  trained={}
  for seed in range(100,104):
    tr,ho=e2.split(setting,seed); Ntr,Nho=len(tr),len(ho); X,Y,tid,w=sio.pack(tr)
    net=sio.Net(arm,Ntr+Nho,seed,hid=H); sio.train(net,X,Y,tid,w,lr=0.1,max_steps=3000)
    prior=net.p[own][:Ntr].detach().mean(0)
    base={k:v.detach().clone() for k,v in net.p.items()}
    for lam in [0.0,0.01,0.1,1.0]:
      for steps in [100]:
        accs=[];bs=[]
        rng=np.random.default_rng(seed)
        for j,t in enumerate(ho):
          xh,yh=[torch.tensor(a) for a in sio.questions(t)]
          for mode,rep,fit,rest in e2.splits(8,rng):
            if mode!='half': continue
            for k in net.p: net.p[k].data.copy_(base[k])
            with torch.no_grad(): net.p[own][Ntr+j]=prior
            fit_ridge(net,Ntr+j,xh[fit],yh[fit],lam,steps,0.05,own,prior)
            with torch.no_grad():
              out,_=net.forward(xh[rest],torch.full((len(rest),),Ntr+j),hard=True)
              accs.append(float(((out>0).float()==yh[rest]).float().mean()))
              bs.append(float((yh[rest]==(1.0 if yh[fit].mean()>0.5 else 0.0)).float().mean()))
        trained.setdefault((lam,steps),[]).append((np.mean(accs),np.mean(bs)))
  for k,v in trained.items(): print(arm,k,'acc',round(np.mean([a for a,b in v]),3),'base rate',round(np.mean([b for a,b in v]),3),flush=True)
