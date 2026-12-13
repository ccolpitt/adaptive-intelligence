import sys, time, json
from rnet import *
from tasks2 import make_tasks2
T = make_tasks2()
H = int(sys.argv[1]); meth = sys.argv[2]; lam = float(sys.argv[3]); lr = float(sys.argv[4]) if len(sys.argv) > 4 else 0.03
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
t0 = time.time()
net, r = method(meth, T["Y"], T["skill"], H, seed, lr=lr, lam=lam, verbose=True)
print(H, meth, lam, lr, round(time.time() - t0, 1), json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
