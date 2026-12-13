import numpy as np
from emb import *
for task, nmax in [("equal", 8), ("less", 8), ("succ", 8), ("add", 6)]:
    for seed in range(100, 104):
        a, b, y = questions(task, nmax)
        op = np.full(len(a), OPS.index(task))
        net = EmbNet(8, 3, np.random.default_rng(seed))
        st = pair_stats(net.E, range(nmax), np.random.default_rng(1), 200)
        net.train(a, b, op, y, 3000)
        s = pair_stats(net.E, range(nmax), np.random.default_rng(1), 200)
        print(task, seed, "acc", net.acc(a, b, op, y), "init rho %.2f" % st["rho"],
              "rho %.2f null95 %.2f pc1 %.2f line %.2f" % (s["rho"], s["null_p95"], s["pc1_share"], s["pc1_vs_value"]), flush=True)
