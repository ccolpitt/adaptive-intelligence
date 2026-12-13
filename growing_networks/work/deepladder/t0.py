import time, dl
for t,N,L,pf,lr in [("B2",16,2,(0,1.0),0.03),("B2",16,2,(1.0,1.0),0.03),("B3",24,2,(0,1.0),0.03),("B4",16,2,(0,1.0),0.03),("B4",16,2,(0,0.5),0.1)]:
    t0=time.time(); r=dl.fit_alone(t,N,7100,layers=L,pf=pf,lr=lr); print(t,N,L,pf,lr,r["ok"],r["steps"],"%.3g"%r["work"],"%.1fs"%(time.time()-t0),flush=True)
