"""st002: do the digit vectors (embeddings) take on the meaning of the numbers?
Run: taskset -c 2 .venv/bin/python growing_networks/work/streams/st002.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sl import *
from emb import *
import reg

ID = "st002-embedding-meaning"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(6000, 6010)))
args = ap.parse_args()
TASKS = [("equal", 8), ("less", 8), ("succ", 8), ("add", 6)]
STEPS, H, D = 4000, 8, 3
pred = {"all": [
    {"measure": "rho", "arm": "less", "is": ">=", "value": 0.8},
    {"measure": "rho", "arm": "add", "is": ">=", "value": 0.7},
    {"measure": "rho", "arm": "equal", "is": "<=", "value": 0.3},
    {"measure": "rho", "arm": "equal", "is": "<", "than_arm": "less", "times": 0.5},
    {"measure": "rho", "arm": "init", "is": "<=", "value": 0.3},
    {"measure": "mastered", "arm": "less", "is": ">=", "value": 1, "stat": "min"},
]}
reg.register(ID, "When a task is shown as symbols with one shared learned vector per digit, do digits that are close in value get close vectors, more than shuffled symbols would, and does this depend on whether order matters in the task?",
    "Where order matters (less, add) the vectors must line digits up, so distance in value should track distance between vectors. Where only sameness matters (equal) there is no pressure for order, so the correlation should be near the shuffled-symbol level.",
    pred,
    {"equal": "task equal, digits 0..7", "less": "task less, digits 0..7", "succ": "task 'b is a+1', digits 0..7",
     "add": "task add, digits 0..5", "init": "the same embeddings before any training (control); equal/less/succ/add pooled"},
    [t for t, _ in TASKS], args.seeds, {"steps": STEPS, "hidden": H, "embedding_size": D, "lr": 0.02, "perms": 1000},
    "taskset -c 2 .venv/bin/python growing_networks/work/streams/st002.py", "growing_networks/work/streams/st002.py",
    "one-hot symbol -> learned vector shared by both positions", dry=args.dry)
res = {"arms": {t: {} for t, _ in TASKS}}
res["arms"]["init"] = {"rho": []}
extra = {}
for task, nmax in TASKS:
    rows = []
    for seed in args.seeds:
        a, b, y = questions(task, nmax)
        op = np.full(len(a), OPS.index(task))
        net = EmbNet(H, D, np.random.default_rng(seed))
        s0 = pair_stats(net.E, range(nmax), np.random.default_rng(seed))
        res["arms"]["init"]["rho"].append(s0["rho"])
        done = net.train(a, b, op, y, STEPS)
        s = pair_stats(net.E, range(nmax), np.random.default_rng(seed))
        s.update(mastered=int(done is not None), acc=net.acc(a, b, op, y), steps=done, E=net.E.round(3).tolist())
        rows.append(s)
    for k in ("rho", "null_mean", "null_p95", "p", "pc1_share", "pc1_vs_value", "mastered", "acc"):
        res["arms"][task][k] = [r[k] for r in rows]
    extra[task] = [r["E"] for r in rows]
    print(f"{task:6s} rho mean {np.mean(res['arms'][task]['rho']):.2f}  null95 mean {np.mean(res['arms'][task]['null_p95']):.2f}  "
          f"seeds above null95 {sum(r['rho'] > r['null_p95'] for r in rows)}/{len(rows)}  line corr {np.mean(res['arms'][task]['pc1_vs_value']):.2f}  mastered {sum(res['arms'][task]['mastered'])}", flush=True)
print("init rho mean %.2f" % np.mean(res["arms"]["init"]["rho"]))
out = reg.report(ID, res, "10 fresh seeds 6000-6009. rho = Spearman between |i-j| and Euclidean distance of the two digit vectors over all digit pairs; null_p95 = 95th percentile of rho when digit labels are shuffled (1000 shuffles) on the same vectors.", dry=args.dry)
print(out)
json.dump(dict(res=res, E=extra), open(__file__.replace(".py", "_results.json"), "w"))
