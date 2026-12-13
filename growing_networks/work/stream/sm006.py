"""sm006: do squeezed recurrent networks answer more held-back sums only because they are not finished learning? 4 hidden neurons, weight decay 0.01,
cap 20000 steps (sm003 used 8000), recurrent (all hidden neurons read all last values) against a 4-symbol window, same sentences and splits.
Run: taskset -c 4 .venv/bin/python growing_networks/work/stream/sm006.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sl8 import *
import reg8

ID = "sm006-squeezed-recurrent-finished"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(8600, 8610)))
args = ap.parse_args()
ARMS = {"full_4wd": ("full", 0), "win3_4wd": (None, 3)}
CAP = 20000
pred = {"all": [
    {"measure": "mastered", "arm": "full_4wd", "is": ">=", "value": 0.7, "stat": "mean"},
    {"measure": "heldback_add", "arm": "full_4wd", "is": ">=", "value": 0.3, "stat": "mean"},
    {"measure": "heldback_add", "arm": "full_4wd", "is": ">", "than_arm": "win3_4wd", "times": 1.2, "stat": "mean"},
]}
reg8.register(ID, "In sm003 recurrent networks with 4 hidden neurons and weight decay answered 0.53 of held-back sums but mastered the training sentences on only 2 of 10 seeds in 8000 steps. With 20000 steps, do they master the training sentences, and do they still answer more held-back sums than a window network of the same size?",
    "The extra held-back accuracy is a property of the squeeze, not of being unfinished: if recurrent networks are given time to master the training sentences, held-back sums stay at 0.3 or more and above 1.2 times the window network's.",
    pred, {k: f"recurrent={v[0]}, delayed lags={v[1]}, hidden=4, lr 0.03, weight decay 0.01, cap {CAP}" for k, v in ARMS.items()},
    ["less", "add", "sub", "next", "max"], args.seeds, {"cap_steps": CAP, "loss": "last symbol only", "embedding_dim": 4},
    "taskset -c 4 .venv/bin/python growing_networks/work/stream/sm006.py", "growing_networks/work/stream/sm006.py", dry=args.dry, follows=["sm003-heldback-stream"])
cls = classes_of(all_rows(KINDS), last_only=True)
res = {"arms": {a: {"mastered": [], "steps": [], "train_acc": [], **{f"heldback_{k}": [] for k in KINDS}} for a in ARMS}}
for seed in args.seeds:
    rng = np.random.default_rng(seed)
    parts = {k: split(sentences(k), rng) for k in KINDS}
    tr = stack(*[parts[k][0] for k in KINDS])
    for a, (rec, win) in ARMS.items():
        net = Net(4, 4, np.random.default_rng(seed), cls, K=4, rec=rec, win=win)
        s = net.train(tr, CAP, 0.03, last_only=True, wd=0.01)
        d = res["arms"][a]
        d["mastered"].append(int(s is not None)); d["steps"].append(s); d["train_acc"].append(net.acc_last(tr))
        for k in KINDS:
            d[f"heldback_{k}"].append(net.acc_last(parts[k][1]))
    print("seed", seed, {a: (res["arms"][a]["mastered"][-1], round(res["arms"][a]["heldback_add"][-1], 2)) for a in ARMS}, flush=True)
for a, d in res["arms"].items():
    print(a, "mastered", np.mean(d["mastered"]), "train acc", round(float(np.mean(d["train_acc"])), 3), {k: round(float(np.mean(d["heldback_" + k])), 2) for k in KINDS})
print(reg8.report(ID, res, "Held-back accuracy at the step the training sentences were all right, or at the cap.", dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_dry_results.json" if args.dry else "_results.json"), "w"))
