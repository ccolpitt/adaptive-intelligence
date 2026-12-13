"""st005: a real stream of symbols (network 0.3 run_stream, delayed connections) against the same tasks at fixed positions.
Run: taskset -c 2 .venv/bin/python growing_networks/work/streams/st005.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import stm
import reg

ID = "st005-symbol-stream"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(6000, 6010)))
args = ap.parse_args()
JOBS = [("add", [("add", 4)]), ("all", stm.TASKS4)]
pred = {"all": [
    {"measure": "mastered:all", "arm": "stream", "is": ">=", "value": 1, "stat": "min"},
    {"measure": "mastered:add", "arm": "stream", "is": ">=", "value": 1, "stat": "min"},
    {"measure": "compute:all", "arm": "stream", "is": ">", "than_arm": "fixed", "times": 2.0},
    {"measure": "compute:add", "arm": "stream", "is": ">", "than_arm": "fixed", "times": 2.0},
    {"measure": "hidden:all", "arm": "stream", "is": ">=", "than_arm": "fixed", "times": 1.0},
    {"measure": "memory:all", "arm": "stream", "is": ">", "than_arm": "fixed", "times": 1.0},
]}
reg.register(ID, "When the symbols are shown one at a time and the answer is asked at the end, can network 0.3 with delayed connections learn the tasks, and what does it cost against the fixed-position version?",
    "The stream version cannot be answered without remembering the first digit and the operator, so delayed connections are needed. It must keep three symbols alive through the hidden layer, so it should cost at least twice the compute of the fixed form and not fewer hidden neurons.",
    pred, {"fixed": "network 0.3, 20 input nodes (two digit positions, operator), one step, no delayed connection",
           "stream": "network 0.3, 13 input nodes, four steps (a, operator, b, '='), every hidden neuron feeds every hidden neuron with delay 1"},
    ["add", "add, less, equal, succ together"], args.seeds, {"max_steps": 4000, "lr": 0.02, "sizes": [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20]},
    "taskset -c 2 .venv/bin/python growing_networks/work/streams/st005.py", "growing_networks/work/streams/st005.py",
    "one-hot symbols; 13 answer symbols, identity output activation, cross-entropy per answer node", dry=args.dry)
res = {"arms": {"fixed": {}, "stream": {}}}
for job, tasks in JOBS:
    for kind in ("fixed", "stream"):
        rows = [stm.min_size(kind, tasks, s) for s in args.seeds]
        for k in ("mastered", "hidden", "steps", "compute", "memory", "connections"):
            res["arms"][kind][f"{k}:{job}"] = [r[k] for r in rows]
        v = lambda k: np.median([x for x in res["arms"][kind][f"{k}:{job}"] if x is not None])
        print(f"{job:4s}{kind:7s} mastered {sum(res['arms'][kind]['mastered:'+job])}/{len(args.seeds)} hidden {v('hidden'):.1f} steps {v('steps'):.0f} compute {v('compute'):.3g} memory {v('memory'):.0f}", flush=True)
out = reg.report(ID, res, "Seeds 6000-6009. compute = multiplications + additions counted by network 0.3 (forward, backward, update; zero-valued sources skipped), over the successful run only. memory = stored weights + biases.", dry=args.dry)
print(out)
json.dump(res, open(__file__.replace(".py", "_results.json"), "w"))
