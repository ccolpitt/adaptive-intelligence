"""sm001: the smallest memory that gets the last symbol of every sentence right (235 sentences, five kinds), one symbol at a time.
Run: taskset -c 4 .venv/bin/python growing_networks/work/stream/sm001.py [--dry] [--seeds ...] [--out FILE]
--dry registers nothing and writes results to sm001_dry_results.json (never the registered file)."""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/../arith_language")
from sl8 import *
import lang
import reg8

ID = "sm001-smallest-memory"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(8100, 8110)))
args = ap.parse_args()
CAP = 4000
# (recurrent kind, number of delayed lags, hidden, learning rate): cheapest setting that mastered 3 of 3 on tuning seeds 9100-9102
ARMS = {"none": (None, 0, 64, 0.06), "win2": (None, 2, 64, 0.06), "win3": (None, 3, 24, 0.06), "win4": (None, 4, 24, 0.06),
        "own": ("own", 0, 64, 0.03), "full": ("full", 0, 16, 0.06)}
pred = {"all": [
    {"measure": "mastered", "arm": "win3", "is": ">=", "value": 0.9, "stat": "mean"},
    {"measure": "mastered", "arm": "full", "is": ">=", "value": 0.9, "stat": "mean"},
    {"measure": "mastered", "arm": "own", "is": ">=", "value": 0.9, "stat": "mean"},
    {"measure": "mastered", "arm": "win2", "is": "<=", "value": 0.1, "stat": "mean"},
    {"measure": "mastered", "arm": "none", "is": "<=", "value": 0.1, "stat": "mean"},
    {"measure": "compute", "arm": "win3", "is": "<", "than_arm": "full", "times": 1.0},
    {"measure": "compute", "arm": "full", "is": "<", "than_arm": "own", "times": 1.0},
]}
reg8.register(ID, "Which delayed connections are needed to get the last symbol of every one of 235 arithmetic sentences (five kinds) right when the symbols are read one at a time? How large, how many steps, how much work?",
    "The answer symbol depends on the first number, the operator and the second number, all of which come before the '=' that is being read. So a network with no delayed connection, or one that sees only 3 symbols, cannot do it; seeing 4 symbols at once (the first number, the operator, the second number and '=') is enough with no hidden memory; hidden neurons that read all other neurons' last values need fewer hidden neurons than each neuron reading only its own last value.",
    pred, {k: f"recurrent={v[0]}, delayed input lags={v[1]}, hidden={v[2]}, lr={v[3]}" for k, v in ARMS.items()} | {"fixed": "round-seven fixed-position network (lang.Net, 24 hidden, lr 0.05) for reference"},
    ["less", "add", "sub", "next", "max"], args.seeds,
    {"cap_steps": CAP, "embedding_dim": 4, "settings": "cheapest of a small grid that mastered 3 of 3 on seeds 9100-9102", "loss": "last symbol only"},
    "taskset -c 4 .venv/bin/python growing_networks/work/stream/sm001.py", "growing_networks/work/stream/sm001.py", dry=args.dry,
    follows=["lg001b-milestone-ratio", "st005-symbol-stream"])
rows = all_rows(KINDS)
cls = classes_of(rows, last_only=True)
res = {"arms": {a: {"mastered": [], "steps": [], "compute": [], "hidden": [], "delayed_links": []} for a in list(ARMS) + ["fixed"]}}
frows = lang.all_rows(lang.KINDS)
for seed in args.seeds:
    for a, (rec, win, h, lr) in ARMS.items():
        net = Net(h, 4, np.random.default_rng(seed), cls, K=4, rec=rec, win=win)
        s = net.train(rows, CAP, lr, last_only=True)
        d = res["arms"][a]
        d["mastered"].append(int(s is not None)); d["steps"].append(s); d["compute"].append(net.compute if s is not None else None)
        d["hidden"].append(h); d["delayed_links"].append(int(net.Mj.sum() + net.Mh.sum()))
    net = lang.Net(24, 4, np.random.default_rng(seed), lang.classes_of(frows))
    s = net.train(frows, CAP, 0.05)
    d = res["arms"]["fixed"]
    d["mastered"].append(int(s is not None)); d["steps"].append(s); d["compute"].append(net.compute if s is not None else None)
    d["hidden"].append(24); d["delayed_links"].append(0)
    print("seed", seed, {a: (res["arms"][a]["steps"][-1], res["arms"][a]["compute"][-1]) for a in res["arms"]}, flush=True)
for a, d in res["arms"].items():
    ok = [c for c in d["compute"] if c is not None]
    print(f"{a:6s} mastered {np.mean(d['mastered']):.2f}  median steps {np.median([x for x in d['steps'] if x is not None]) if ok else None}  median compute {np.median(ok) if ok else None}")
print(reg8.report(ID, res, "Last symbol only. Compute counts multiply-adds; a window network is charged only for the step that gives the answer. Delayed links: delayed input links (one per lag and hidden neuron) plus delayed hidden links.", dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_dry_results.json" if args.dry else "_results.json"), "w"))
