"""Unregistered pilot on tuning seeds 8100-8104: how big is 'smallest that fits', and how long does a run take."""
import sys, time, json
from sq import *
TASKS = {"sumdiff": ("add", [3, 4, 6, 8, 12]), "compare": ("add", [1, 2, 3, 4, 8, 20]),
         "calc": ("add", [4, 6, 8, 16, 32]), "pointer": ("add", [6, 8, 16, 32])}
which = sys.argv[1:] or list(TASKS)
out = {}
for name in which:
    kind, sizes = TASKS[name]
    for wd in (0.0, 0.01):
        for h in sizes:
            t0 = time.time(); rs = []
            for seed in range(8100, 8105):
                t = make_task(name, seed)
                net, r = run_plain(t, h, kind, seed, wd=wd, cap=3000)
                rs.append(r)
            print(f"{name} wd{wd} h{h}: fit {sum(r['fit'] for r in rs)}/5 held(all runs) {mean([r['held'] for r in rs]):.2f} held(fit) {mean([r['held'] for r in rs if r['fit']])} steps {median([r['steps'] for r in rs])} work {median([r['work'] for r in rs])} {time.time()-t0:.1f}s", flush=True)
    t = make_task(name, 8100); print(name, "baselines seed 8100", t.baselines, "n held", len(t.he), "train", len(t.tr), flush=True)
