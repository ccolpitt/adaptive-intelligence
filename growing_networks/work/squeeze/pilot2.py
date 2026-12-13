import sys, time
from sq import *
G = {"calc": [("add", [2, 3]), ("prod", [1, 2, 3, 4, 8, 16])],
     "pointer": [("add", [1, 2, 3, 4]), ("prod", [1, 2, 3, 4, 8, 16]), ("softmax", [1, 2, 3, 4, 6])]}
for name, lst in G.items():
    for kind, sizes in lst:
        for wd in (0.0, 0.01):
            for h in sizes:
                t0 = time.time(); rs = []
                for seed in range(8100, 8105):
                    t = make_task(name, seed)
                    net, r = run_plain(t, h, kind, seed, wd=wd, cap=4000); rs.append(r)
                print(f"{name} {kind} wd{wd} h{h}: fit {sum(r['fit'] for r in rs)}/5 held(all) {mean([r['held'] for r in rs]):.2f} held(fit) {mean([r['held'] for r in rs if r['fit']])} work {median([r['work'] for r in rs])} {time.time()-t0:.1f}s", flush=True)
