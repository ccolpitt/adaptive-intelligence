import time
from sq import *
for h, wd in [(20, 0.01), (20, 0.1), (8, 0.1)]:
    t0 = time.time(); out = []
    for seed in range(8100, 8103):
        t = make_task("sumdiff", seed); net = build(t, h, "add", seed)
        s, _, rec = train(net, t, 30000, wd=wd, after=[0, 1000, 3000, 10000, 20000])
        out.append((s, {k: round(v[0], 2) for k, v in rec.items()}, round(net.conns())))
    print(h, wd, out, f"{time.time()-t0:.0f}s", flush=True)
