import numpy as np, sys
from heldout import *
a, b, y = questions("add", NMAX)
op = np.zeros(len(a), int)
for h, d, wd, steps in [(2, 1, 0, 3000), (2, 3, 0, 3000), (4, 3, 0.0, 3000), (4, 3, 0.01, 3000), (4, 2, 0.003, 3000), (8, 3, 0.01, 3000), (4, 3, 0.03, 3000)]:
    te_acc, tr_acc = [], []
    for seed in range(100, 106):
        tr, te = split(seed)
        net = EmbNet(h, d, np.random.default_rng(seed))
        net.train(a[tr], b[tr], op[tr], y[tr], steps, wd=wd)
        te_acc.append(net.acc(a[te], b[te], op[te], y[te])); tr_acc.append(net.acc(a[tr], b[tr], op[tr], y[tr]))
    print(h, d, wd, steps, "test %.2f train %.2f" % (np.mean(te_acc), np.mean(tr_acc)), flush=True)
