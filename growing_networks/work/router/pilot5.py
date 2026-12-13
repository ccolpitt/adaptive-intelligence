import sys, time
from rlib import *
from tasks2 import make_tasks2
T = make_tasks2()
Y, sk = T["Y"], T["skill"]
K = Y.shape[0]


def fixed(mode, H, k, seed, act="tanh", lr=0.03, steps=6000):
    g = torch.Generator().manual_seed(seed)
    net = Shared(K, H, act, seed, use_G=True)
    m = torch.zeros(K, H, dtype=torch.bool)
    if mode == "random":
        for t in range(K):
            m[t, torch.randperm(H, generator=g)[:k]] = True
    else:   # skill region: skill s owns neurons [s*R, (s+1)*R), k = R
        R = k
        for t in range(K):
            m[t, sk[t] * R:(sk[t] + 1) * R] = True
    net.hard = m
    o = train_shared(net, Y, lr=lr, max_steps=steps, fix_hard=True)
    ok = net.acc_ok(Y)
    return int(ok.sum()), o["steps"], float(m.sum(1).float().mean())


for mode, H, k, lr in [("random", 64, 14, 0.1), ("random", 64, 24, 0.1), ("skill", 36, 12, 0.1), ("skill", 48, 16, 0.1), ("random", 64, 14, 0.01)]:
    t0 = time.time()
    print(mode, H, k, fixed(mode, H, k, 1, lr=lr), round(time.time() - t0), flush=True)
