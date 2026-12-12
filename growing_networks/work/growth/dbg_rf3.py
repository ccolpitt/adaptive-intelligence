import share
from share import *
orig=share.train
def tr(net,active,rng,**kw):
    r=orig(net,active,rng,**kw)
    print("train",sorted(active),kw.get('max_steps'),kw.get('rate'),'->',r,'hidden',net.n_hidden,flush=True)
    return r
share.train=tr
r,net=share.run_rethink_first(0)
print(r)
