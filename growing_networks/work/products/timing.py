import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../brackets"))
from pnet2 import *
import data as bdata
for name in ["B2", "B3", "B4"]:
    t = bdata.task(name)
    for spec in [("a", "a"), ("p", "p"), ("p", "a"), ("a", "p")]:
        for N in [8, 16]:
            t0 = time.time()
            n1 = N // 2
            net = Net2(t["D"], t["nout"], n1, N - n1, *spec, seed=100)
            st, ok = fit(net, t["x"], t["y"], max_steps=1500)
            print(name, spec, N, st, ok, round(time.time() - t0, 1), "s", flush=True)
