"""Separate networks, one for each of the 64 pool tasks: the smallest hidden size that learns each task (the same search as rounds seven to eleven:
sizes 1..24, relu and tanh, two learning rates, three restarts, every try charged). Written once to sep_pool.json; the shared learner is compared with it."""
import json, sys, time
from pathlib import Path
import numpy as np
from flib import *

out = HERE / "sep_pool.json"
if out.exists():
    sys.exit("sep_pool.json exists")
T = make_pool()
t0 = time.time()
r = rlib.separate_search(T["Y"], 12500)
d = dict(names=T["names"], hidden=[int(h) for h in r["hidden"]], kept=[bool(k) for k in r["kept"]], final=[float(x) for x in r["final"]],
         search=[float(x) for x in r["search"]], secs=time.time() - t0)
json.dump(d, open(out, "w"))
print("done", d["secs"], "kept", sum(d["kept"]), "hidden", d["hidden"])
