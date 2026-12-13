import sys, time, json
from rlib import *
from tasks2 import make_tasks2
from prune import run_prune
T = make_tasks2()
H = int(sys.argv[1]); act = sys.argv[2]; frac = float(sys.argv[3])
t0 = time.time()
net, r = run_prune(T["Y"], T["skill"], H, act, 1, frac=frac, verbose=True)
print(H, act, frac, round(time.time() - t0, 1), json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
