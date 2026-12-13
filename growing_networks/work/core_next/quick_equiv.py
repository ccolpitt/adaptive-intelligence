import numpy as np, sys
sys.path.insert(0,'.'); sys.path.insert(0,'growing_networks/work/core_next')
import network_v02 as old, network_v03 as new
rng=np.random.default_rng(0)
def build(mod, seed, nh=6):
    r=np.random.default_rng(seed); net=mod.Network(3,2,"tanh","sigmoid")
    hs=[net.add_node(bias=float(r.normal(0,.3))) for _ in range(nh)]
    for h in hs:
        for i in net.input_ids: net.add_connection(i,h,float(r.normal(0,1)))
    for k,h in enumerate(hs):
        for h2 in hs[k+1:]:
            if r.random()<.5: net.add_connection(h,h2,float(r.normal(0,1)))
    for h in hs:
        for o in net.output_ids: net.add_connection(h,o,float(r.normal(0,1)))
    return net
x=rng.normal(size=(20,3)); y=rng.normal(size=(20,2))
a=build(old,1); b=build(new,1)
print(np.abs(a.run(x)-b.run(x)).max(), np.abs(b.run(x,fast=False)-b.run(x)).max())
ea,ga,ba=a.error_and_slopes(x,y); eb,gb,bb=b.error_and_slopes(x,y)
print(abs(ea-eb),np.abs(ga-gb).max(),np.abs(ba-bb).max())
