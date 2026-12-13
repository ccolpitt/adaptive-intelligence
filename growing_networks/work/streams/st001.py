"""st001: add (and three other tasks) taught from nothing, from numbers against from symbols at fixed positions.
Run: taskset -c 2 .venv/bin/python growing_networks/work/streams/st001.py [--dry] [--seeds 6000 6001 ...]"""
import sys, json, argparse, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sl import *
import reg

ID = "st001-symbols-from-nothing"
ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--seeds", type=int, nargs="*", default=list(range(6000, 6010)))
args = ap.parse_args()
TASKS = [("add", 4), ("less", 8), ("equal", 8), ("succ", 8)]
pred = {"all": [
    {"measure": "mastered:add", "arm": "symbols", "is": ">=", "value": 1, "stat": "min"},
    {"measure": "hidden:add", "arm": "symbols", "is": "<=", "value": 3},
    {"measure": "compute:add", "arm": "symbols", "is": ">", "than_arm": "numbers", "times": 1.0},
    {"measure": "hidden:equal", "arm": "symbols", "is": ">", "than_arm": "numbers", "times": 1.0},
]}
reg.register(ID, "Taught from nothing, how big a network and how much work does a task need when it is shown as symbols at fixed positions, against shown as numbers?",
    "Every task is already a choice among symbols. With one input node per symbol per position no delayed connection is needed, so a lookup network can master it. Symbols give a network nothing to interpolate with, so they should cost more compute than the number code, and a task that needs a table (equal) more hidden neurons.",
    pred, {"numbers": "number code 2v/7-1 at two input nodes; fresh network, smallest hidden count from (1,2,3,4,5,6,8,10,12,16,24) that masters in 4000 Adam steps",
           "symbols": "one-hot symbol at each of two positions (16 input nodes); same search"},
    [t for t, _ in TASKS], args.seeds, {"max_steps": 4000, "lr": 0.02, "loss": "softmax cross-entropy", "optimiser": "Adam"},
    "taskset -c 2 .venv/bin/python growing_networks/work/streams/st001.py", "growing_networks/work/streams/st001.py", "number code / one-hot symbols (see sl.py)", dry=args.dry)
res = {"arms": {"numbers": {}, "symbols": {}}}
for arm, chan in (("numbers", "num"), ("symbols", "sym")):
    for task, nmax in TASKS:
        rows = []
        for seed in args.seeds:
            X, y = task_data(task, chan, nmax)
            net, s, search = min_size(X, y, seed)
            rows.append(dict(mastered=int(net is not None), hidden=net.h if net else None, steps=s,
                             compute=net.compute if net else None, memory=net.memory() if net else None, search=search))
        for k in ("mastered", "hidden", "steps", "compute", "memory", "search"):
            res["arms"][arm][f"{k}:{task}"] = [r[k] for r in rows]
for task, _ in TASKS:
    for arm in ("numbers", "symbols"):
        a = res["arms"][arm]
        print(f"{task:6s}{arm:9s} mastered {sum(a['mastered:'+task])}/{len(args.seeds)} hidden median {np.median([x for x in a['hidden:'+task] if x]):.1f}  steps median {np.median([x for x in a['steps:'+task] if x]):.0f}  compute median {np.median([x for x in a['compute:'+task] if x]):.3g}  memory {np.median([x for x in a['memory:'+task] if x]):.0f}")
out = reg.report(ID, res, "10 fresh seeds 6000-6009; compute counts multiply-adds of the successful run only (search over smaller sizes reported as search:*).", dry=args.dry)
print(out)
json.dump(res, open(__file__.replace(".py", "_results.json"), "w"))
