import time, torch
from mixlib import *
g=game("d44k4")
t=time.time(); tr=part_set(g,20000,1); te=part_set(g,4000,2); print("sets",time.time()-t, tr[2].mean(0), te[2].mean(0))
torch.manual_seed(1); net=MixNet()
print(train_parts(net,g,tr,te,1))
print(move_picking(net,g,*[a[:1500] for a in te]))
