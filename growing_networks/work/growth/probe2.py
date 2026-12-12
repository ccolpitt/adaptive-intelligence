import numpy as np, sys
from share import *
from probe1_lib import fixed_net
act = {j:t for j,t in enumerate(SEQ4)}
tot=0; hard=0; fade=0
for s in range(10):
    net=fixed_net(4,s,0.3)
    if train(net,act,np.random.default_rng(s),grow=False,max_steps=3000) is None: continue
    tot+=1
    # hard removal of each node, retrain 2000
    okh=False
    for n in net.hidden_ids:
        c=net.copy(); c.remove_node(n)
        if train(c,act,np.random.default_rng(0),grow=False,max_steps=2000) is not None: okh=True; break
    hard+=okh
    # fade: for each node, shrink outgoing weights 5%/step while training on all, then remove
    okf=False
    x=REP.inputs(SEQ4[0])
    for n in net.hidden_ids:
        c=net.copy(); j=c.index(n)
        for t in range(400):
            y=masked_y(c,x,act); c.gradient_step(x,y,0.5)
            c.weight[j,:]*=0.97
        c.remove_node(n)
        if train(c,act,np.random.default_rng(0),grow=False,max_steps=1000) is not None: okf=True; break
    fade+=okf
    print(s,okh,okf,flush=True)
print("nets",tot,"hard",hard,"fade",fade)
