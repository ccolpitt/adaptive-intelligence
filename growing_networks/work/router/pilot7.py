import sys, time
import numpy as np
from rinst import *
from tasks2 import make_tasks2
T = make_tasks2()
C, Y, sk = T["code"], T["Y"], T["skill"]
H = int(sys.argv[1]); lam = float(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
rng = np.random.default_rng(seed)
hold = np.concatenate([rng.choice(np.where(sk == s)[0], 2, replace=False) for s in range(3)])
tr = np.setdiff1d(np.arange(24), hold)
t0 = time.time()
net = INet(C.shape[1], H, seed)
o = fit_inst(net, C[tr], Y[tr], lam=lam)
acc_tr, op_tr = evaluate(net, C[tr], Y[tr])
acc_ho, op_ho = evaluate(net, C[hold], Y[hold])
print(H, lam, round(time.time() - t0), o["done"], o["steps"], "train right", int((acc_tr == 1).sum()), "/", len(tr), "open mean %.1f" % op_tr.mean(),
      "held acc", acc_ho.numpy().round(3), "held open", op_ho.numpy(), "names", [T["names"][i] for i in hold], flush=True)
