import numpy as np
from share import *
def fixed_net(h, seed, scale):
    rng=np.random.default_rng(seed); net=fresh(3,4,rng)
    for _ in range(h):
        n=net.add_node()
        for s in net.input_ids+[x for x in net.hidden_ids if x!=n]:
            net.add_connection(s,n,float(rng.normal(0,scale)))
        for d in net.output_ids: net.add_connection(n,d,float(rng.normal(0,scale)))
    return net
