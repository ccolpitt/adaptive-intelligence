"""Pilot (not registered): is a network trained to make descriptions findable any better at new tasks? Seeds 100, 101."""
import time
import numpy as np
from growing_networks.work.language import descr as D, descr_meta as M, sched_tasks as T

NUMS = T.POOL
NT = 40
for seed in (100, 101):
    rng = np.random.default_rng(1000 + seed)
    perm = rng.permutation(NT)
    tr, ho = [int(i) for i in perm[:32]], [int(i) for i in perm[32:]]
    net = D.Net(NT, d=4, hidden=16, seed=seed)
    t = time.time()
    s0 = M.train_meta(net, tr, NUMS, 1500, rate=1.0, inner_steps=5, inner_rate=2.0, m=4, seed=seed, start=np.zeros(4))
    print("trained", round(time.time() - t, 1), "s", flush=True)
    for m in (2, 4, 8):
        acc, sc = [], []
        for h in ho:
            for k in range(3):
                rows = sorted(np.random.default_rng(h * 10 + k + m).choice(8, m, replace=False).tolist())
                acc.append(D.fit_description(net, NUMS[h], rows, 5, rate=2.0, start=s0)[3])
                sc.append(D.scratch(NUMS[h], rows, 300, hidden=16, seed=h, rate=2.0)[2])
        tra = [D.fit_description(net, NUMS[h], sorted(np.random.default_rng(h + m).choice(8, m, replace=False).tolist()), 5, rate=2.0, start=s0)[3] for h in tr]
        print(seed, "m", m, "held-out", round(np.mean(acc), 3), "fresh net", round(np.mean(sc), 3), "training tasks, same procedure", round(np.mean(tra), 3), flush=True)
