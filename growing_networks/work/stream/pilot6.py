import sys, time, numpy as np
import grow8
from sl8 import *
rows = all_rows(KINDS); cls = classes_of(rows, last_only=True)
grow8.HMAX = 24
orig = grow8.candidates
def small(net, rng, kinds=("neuron", "hlink", "ilink"), n=(2, 4, 4)):
    return orig(net, rng, kinds, n)
grow8.candidates = small
for lr in (0.03, 0.06):
    for seed in (9100, 9101):
        t = time.time()
        r = grow8.run(rows, np.random.default_rng(seed), cls, "scored", lr=lr, probe=15, compute_cap=6e9)
        print(lr, seed, {k: v for k, v in r.items() if k not in ("net", "events")}, len(r["events"]), [e[1][0] for e in r["events"]], round(time.time() - t), "s", flush=True)
