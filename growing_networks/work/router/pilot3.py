import sys, time, json
from rlib import *
from tasks2 import make_tasks2
from runs import *
T = make_tasks2()
Y, sk = T["Y"], T["skill"]
H = int(sys.argv[1]); act = sys.argv[2]; meth = sys.argv[3]
lam = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
lr = float(sys.argv[5]) if len(sys.argv) > 5 else 0.03
t0 = time.time()
if meth == "open":
    net, r = run_open(Y, sk, H, act, 1, lr=lr)
elif meth == "greedy":
    net, r = run_greedy(Y, sk, H, act, 1, lr=lr)
else:
    net, r = run_pen(Y, sk, H, act, 1, useG=True, lam=lam, lr=lr, greedy=(meth == "pen+greedy"))
print(H, act, meth, lam, lr, round(time.time() - t0, 1), json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
