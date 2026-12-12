from pilot_r3e import *
for seed in range(200,210):
    rng=np.random.default_rng(seed); net=fresh(4,1,rng)
    for _ in range(2): add_connected_node(net,rng,scale=0.3)
    st=Stepper("sgd",0.5)
    for step in range(1,3001):
        e,gw,gb=fwd_bwd(net,x,y,"ce")
        out=net._act[:,-1]
        if ((out>0)==(y[:,0]>0)).all(): break
        st.step(net,gw,gb)
    else:
        wrong=int(((out>0)!=(y[:,0]>0)).sum())
        h=net._act[:,[net.index(n) for n in net.hidden_ids]]
        print(seed,"FAIL wrong",wrong,"err %.3f"%e,"hidden std",h.std(0).round(2),"out|w|",[round(float(net.weight[net.index(n),-1]),1) for n in net.hidden_ids])
        continue
    print(seed,"ok",step)
