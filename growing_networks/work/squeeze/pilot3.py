import sys, time
from sq import *
L = {"sumdiff": 20, "compare": 20, "calc": 16, "pointer": 16}
for name, h in L.items():
    for label, kw in [("wd0.003", dict(wd=0.003)), ("wd0.03", dict(wd=0.03)), ("wd0.1", dict(wd=0.1)), ("act0.003", dict(act=0.003)), ("act0.01", dict(act=0.01)), ("act0.03", dict(act=0.03)), ("act0.1", dict(act=0.1))]:
        t0 = time.time(); rs = []
        for seed in range(8100, 8105):
            t = make_task(name, seed); net, r = run_plain(t, h, "add", seed, cap=5000, **kw); rs.append(r)
        print(f"{name} h{h} {label}: fit {sum(r['fit'] for r in rs)}/5 held(fit) {mean([r['held'] for r in rs if r['fit']])} work {median([r['work'] for r in rs])} steps {median([r['steps'] for r in rs])} {time.time()-t0:.1f}s", flush=True)
    t0 = time.time(); rs = []
    for seed in range(8100, 8105):
        t = make_task(name, seed); net, r = run_prune(t, h, "add", seed); rs.append(r)
    print(f"{name} h{h} prune: fit {sum(r['fit'] for r in rs)}/5 held before {mean([r['before_held'] for r in rs]):.2f} after {mean([r['held'] for r in rs]):.2f} work {median([r['before_work'] for r in rs])}->{median([r['work'] for r in rs])} live {median([r['live'] for r in rs])} {time.time()-t0:.1f}s", flush=True)
    t0 = time.time(); rs = []
    for seed in range(8100, 8105):
        t = make_task(name, seed); net, r = run_grow(t, "add", seed); rs.append(r)
    print(f"{name} grow: fit {sum(r['fit'] for r in rs)}/5 held(all) {mean([r['held'] for r in rs]):.2f} hidden {median([r['hidden'] for r in rs])} work {median([r['work'] for r in rs])} {time.time()-t0:.1f}s", flush=True)
