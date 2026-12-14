import sys, time
from exlib import *
H=int(sys.argv[1]); mu=float(sys.argv[2]); lam=float(sys.argv[3]); seed=int(sys.argv[4]); steps=int(sys.argv[5])
T=make_tasks30(); tr=T["train"]
net=ENet(H,16,seed); t0=time.time()
r=train(net,T["Y"][tr],T["C"][tr],[(np.arange(len(tr)),None)],lam=lam,mu=mu,max_steps=steps)
m=measure(net,T,tr)
print(r, round(time.time()-t0), {k:v for k,v in m.items() if k not in("M","nopen")})
print(held_out(net,T,m["M"]))
