import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onenet import *
from nh_tasks import *
tasks, D, nout = bracket_tasks()
print([(t["name"], t["x"].shape, t["y"].shape, len(t["cols"])) for t in tasks])
for n in (4, 8):
    tt, D2, no2 = truth_tasks("random", n, 1)
    L = Learner(tt, D2, n, no2, 1); t0 = time.time(); r = L.run()
    print("tt", n, r["all_ok"], r["H"], r["steps"], f"{r['ledger']:.3g}", f"{r['seconds']:.2f}s")
