import sys, json, copy
sys.dont_write_bytecode = True
import run
from gs import *
hp = dict(HPG, layer="flat", lr=0.1, n0=16, grow=8, n_old=1, lr_old=0.5, keep=True)
tasks = run.get_tasks("nested", 4)
def trial(net, t, steps=10, q=32):
    n = copy.deepcopy(net); n.params(); n.opt(0.1); x, y = t["x"][:q], t["y"][:q]
    with torch.no_grad(): L0 = bce(n.forward(x), y).item()
    for _ in range(steps): n.o.zero_grad(); bce(n.forward(x), y).backward(); n.o.step()
    with torch.no_grad(): L1 = bce(n.forward(x), y).item()
    return L0, L1, n.C()
for sd in [600, 601, 602, 603]:
    for i in [1, 2, 3]:
        r = teach(tasks[:i], sd, hp); net = r["net"]; t = tasks[i]
        net.colmask = torch.maximum(net.colmask, (t["x"].std(0) > 0).float())
        a = trial(net, t)
        f = GNet(net.D, net.nout, hp, sd + 7); f.colmask = net.colmask.clone(); b = trial(f, t)
        print(sd, t["name"], "shared L0 %.3f L1 %.3f (C %d)  fresh L0 %.3f L1 %.3f (C %d)" % (a + b))
