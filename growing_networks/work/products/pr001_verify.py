"""Quick check on other seeds (under ten minutes on one core): can two layers of 8 product neurons learn B2 (and 3 product neurons B1),
and do two layers of the same number of adding neurons? Usage: TASKS=B2,B1 taskset -c 3 .venv/bin/python growing_networks/work/products/pr001_verify.py 900 901 ...
Prints the number of runs (out of the seeds given) that learned every question."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "../brackets"))
from pnet2 import *
import data as bdata
seeds = [int(a) for a in sys.argv[1:]] or list(range(900, 910))
for name in os.environ.get("TASKS", "B2,B1").split(","):
    t = bdata.task(name)
    cfg = {"B2": [("pp", 8, "p", "p"), ("aa", 8, "a", "a")], "B1": [("pp", 3, "p", "p"), ("aa", 3, "a", "a")]}[name]
    for label, N, s1, s2 in cfg:
        ok = 0
        for s in seeds:
            net = Net2(t["D"], t["nout"], N // 2, N - N // 2, s1, s2, seed=s)
            ok += fit(net, t["x"], t["y"], lr=0.03, max_steps=8000)[1]
        print(f"{name} {label} {N} neurons: learned {ok} of {len(seeds)}", flush=True)
