import sys, time
sys.path.insert(0,'.')
from growing_networks.work.language import gnlang
from growing_networks.core import tasks, representations
from growing_networks.experiments import g000_grow_when_stuck as g
for arm in ("plain","grow"):
    s = gnlang.load(f"growing_networks/work/language/strategies/{'gradient-only' if arm=='plain' else 'grow-when-stuck'}.json")
    for t in (tasks.AND, tasks.SAME):
        for seed in (0,1,2):
            t0=time.time()
            a = gnlang.run(s,[t],representations.SIGNED,seed,{"steps":5000})
            b = g.run_one(t,arm,seed)
            ok = all(a[k]==b[k] for k in b)
            print(arm,t.name,seed,ok,{k:a[k] for k in b},b, round(time.time()-t0,2))
