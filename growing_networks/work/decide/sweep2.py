import sys, itertools
from dh import *
cases = [("ops", 4), ("nested", 4), ("mixed", 8), ("ops", 8)]; seeds = [100, 101, 102]
base = {}
T = {}
for fn, n in cases:
    T[(fn, n)] = order_easy(fn, fam(fn, n)); base[(fn, n)] = [separate(fn, T[(fn, n)], s)["compute"] for s in seeds]
for lr, n0, win, stall in itertools.product([0.1], [8, 12, 16], [1, 2], [0.9]):
    hp = dict(lr=lr, n0=n0, window=win, stall=stall); out = []
    for k, ts in T.items():
        rs = [learn(ts, "fresh", s, hp) for s in seeds]
        out.append((k[0], round(float(np.median([r["compute"] / b for r, b in zip(rs, base[k])])), 2), sum(r["all_ok"] for r in rs)))
    print(hp, out, flush=True)
