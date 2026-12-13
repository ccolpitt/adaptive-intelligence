"""pilot for step 5 on tuning seeds 9100-9102: three-term sums from nothing, and after two-term sums."""
import sys, json, numpy as np, time
from sl8 import *
cls = ANSWERS
add3 = sentences("add3"); add2 = sentences("add")
for name, (rec, win, h, lr) in {"full24": ("full", 0, 24, 0.03), "full32": ("full", 0, 32, 0.03), "win5_32": (None, 5, 32, 0.03), "win5_48": (None, 5, 48, 0.03)}.items():
    for seed in (9100, 9101):
        tr, hb = split(add3, np.random.default_rng(seed))
        t0 = time.time()
        net = Net(h, 4, np.random.default_rng(seed), cls, K=5, rec=rec, win=win)
        s = net.train(tr, 3000, lr, last_only=True)
        print(name, seed, "scratch steps", s, "heldback", round(net.acc_last(hb), 3), round(time.time() - t0), "s", flush=True)
        net = Net(h, 4, np.random.default_rng(seed), cls, K=5, rec=rec, win=win)
        s0 = net.train(add2, 3000, lr, last_only=True)
        z = net.acc_last(add3)
        s = net.train(tr, 3000, lr, last_only=True)
        print(name, seed, "after2: pre", s0, "zero-shot acc on all 3-term", round(z, 3), "steps", s, "heldback", round(net.acc_last(hb), 3), flush=True)
