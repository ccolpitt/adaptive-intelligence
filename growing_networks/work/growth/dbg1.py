from ma import *
for tn in ("same_ab","same_bc","parity3"):
  for col in (0,1):
    res=[]
    for s in range(10):
        rng=np.random.default_rng(s); net=fresh(3,2,rng)
        st=train_mt(net,{col:ALL3[tn]},rng,max_steps=3000)
        res.append((st,net.n_hidden))
    print(tn,col,res)
