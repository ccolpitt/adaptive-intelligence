from ma import *
for scale in (0.1,0.3,0.5,1.0,2.0):
  for gate in (True,):
    for tn in ("same_ab","same_bc"):
        ok=0;hs=[];stp=[]
        for s in range(20):
            rng=np.random.default_rng(s); net=fresh(3,2,rng)
            st=train_mt(net,{1:ALL3[tn]},rng,max_steps=3000,scale=scale,gate=gate)
            ok+=st is not None; hs.append(net.n_hidden); stp.append(st)
        print(scale,gate,tn,ok,np.bincount(hs).tolist(),sorted([x for x in stp if x])[len(stp)//2 -1] if ok>10 else '')
