import sys
from rlib import *
from tasks2 import make_tasks2
T = make_tasks2(); Y = T["Y"]; K = 24
H = int(sys.argv[1]); k = int(sys.argv[2]); lr = float(sys.argv[3])
g = torch.Generator().manual_seed(1)
net = Shared(K, H, "tanh", 1, use_G=True)
m = torch.zeros(K, H, dtype=torch.bool)
for t in range(K):
    m[t, torch.randperm(H, generator=g)[:k]] = True
net.hard = m
o = train_shared(net, Y, lr=lr, max_steps=3000, fix_hard=True, log=500)
with torch.no_grad():
    z = net.z(m.float())
print("acc per task", ((z > 0) == (Y.t() > 0)).float().mean(0).numpy().round(3))
