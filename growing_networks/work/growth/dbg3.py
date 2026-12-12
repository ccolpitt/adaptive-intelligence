from ma import *
t=SAME_AB; x=REP.inputs(t)
for seed in range(100,120):
    rng=np.random.default_rng(seed); net=fresh(3,1,rng); act={0:t}
    log=[]; added=[]
    for step in range(1,700):
        y=masked_y(net,x,act); e,g=grad_norm(net,x,y); log.append((e,g)); net.gradient_step(x,y,0.5)
        if all_mastered(net,act): break
        if step==100: add_node_for(net,rng,act,0.3); added.append(step)
    if step>=699 or net.n_hidden>1 or True:
        pass
    # print gradient/err after add at 100..400 every 50
    print(seed,step,[(round(log[i][0],3),round(log[i][1],4)) for i in range(99,min(len(log),400),50)])
