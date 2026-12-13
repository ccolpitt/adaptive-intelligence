"""sm003: held-back sentences when the sentences are read one symbol at a time. A third of each kind is withheld (a different third per seed).
Last-symbol loss, as in round seven, so the figures are comparable (round seven: add 0.04 with 20 hidden, 0.42 with 4 hidden and weight decay 0.01).
Run: taskset -c 4 .venv/bin/python growing_networks/work/stream/sm003.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/../arith_language")
from sl8 import *
import lang
import reg8

ID = "sm003-heldback-stream"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(8300, 8310)))
args = ap.parse_args()
# arm: (recurrent, delayed lags, hidden, lr, weight decay, cap)
ARMS = {"win3_24": (None, 3, 24, 0.03, 0.0, 3000), "full_24": ("full", 0, 24, 0.03, 0.0, 3000),
        "win3_8wd": (None, 3, 8, 0.03, 0.01, 6000), "full_8wd": ("full", 0, 8, 0.03, 0.01, 6000),
        "win3_4wd": (None, 3, 4, 0.03, 0.01, 8000), "full_4wd": ("full", 0, 4, 0.03, 0.01, 8000)}
pred = {"all": [
    {"measure": "heldback_add", "arm": "win3_24", "is": "<=", "value": 0.12, "stat": "mean"},
    {"measure": "heldback_add", "arm": "full_24", "is": "<=", "value": 0.12, "stat": "mean"},
    {"measure": "heldback_add", "arm": "win3_4wd", "is": ">=", "value": 0.25, "stat": "mean"},
    {"measure": "heldback_add", "arm": "full_4wd", "is": ">=", "value": 0.25, "stat": "mean"},
    {"measure": "heldback_add", "arm": "full_4wd", "is": ">", "than_arm": "full_8wd", "times": 1.5, "stat": "mean"},
]}
reg8.register(ID, "Does reading the sentences one symbol at a time change which held-back sentences the network answers? Round seven (symbols at fixed positions): add 0.04 with room (20 hidden), 0.42 squeezed (4 hidden, weight decay 0.01).",
    "What a squeezed network can answer unseen comes from the symbol vectors ordering the digits; reading one symbol at a time uses the same shared vectors, so the pattern should repeat: large networks memorise (add at or below 0.12), 4 hidden neurons with weight decay answer at least 0.25 of held-back sums. Recurrence adds no help to this.",
    pred, {k: f"recurrent={v[0]}, delayed lags={v[1]}, hidden={v[2]}, lr={v[3]}, weight decay={v[4]}, cap={v[5]}" for k, v in ARMS.items()} | {"fixed_4wd": "round-seven network 4 hidden lr 0.03 decay 0.01 cap 8000", "fixed_24": "round-seven network 24 hidden lr 0.05"},
    ["less", "add", "sub", "next", "max"], args.seeds,
    {"embedding_dim": 4, "held_back": "a third of each kind, different per seed", "loss": "last symbol only"},
    "taskset -c 4 .venv/bin/python growing_networks/work/stream/sm003.py", "growing_networks/work/stream/sm003.py", dry=args.dry, follows=["lg007-heldback-small", "sm001-smallest-memory"])
cls = classes_of(all_rows(KINDS), last_only=True)
lcls = lang.classes_of(lang.all_rows(lang.KINDS))
names = list(ARMS) + ["fixed_4wd", "fixed_24"]
res = {"arms": {a: {"mastered": [], "steps": [], "compute": [], **{f"heldback_{k}": [] for k in KINDS + ["all"]}} for a in names}}
for seed in args.seeds:
    rng = np.random.default_rng(seed)
    parts = {k: split(sentences(k), rng) for k in KINDS}
    tr = stack(*[parts[k][0] for k in KINDS])
    lparts = {}
    for k in KINDS:                     # same sentences for the fixed-position network: map by order
        a, b = split(lang.sentences(k), np.random.default_rng(seed * 7 + 1))
        lparts[k] = (a, b)
    ltr = np.concatenate([lparts[k][0] for k in KINDS])
    for a, (rec, win, h, lr, wd, cap) in ARMS.items():
        net = Net(h, 4, np.random.default_rng(seed), cls, K=4, rec=rec, win=win)
        s = net.train(tr, cap, lr, last_only=True, wd=wd)
        d = res["arms"][a]
        d["mastered"].append(int(s is not None)); d["steps"].append(s); d["compute"].append(net.compute)
        accs = {k: net.acc_last(parts[k][1]) for k in KINDS}
        for k in KINDS:
            d[f"heldback_{k}"].append(accs[k])
        d["heldback_all"].append(float(np.mean([net.acc_last(parts[k][1]) * len(parts[k][1]) for k in KINDS]) * len(KINDS) / sum(len(parts[k][1]) for k in KINDS)))
    for a, (h, lr, wd, cap) in {"fixed_4wd": (4, 0.03, 0.01, 8000), "fixed_24": (24, 0.05, 0.0, 3000)}.items():
        net = lang.Net(h, 4, np.random.default_rng(seed), lcls)
        s = net.train(ltr, cap, lr, wd=wd)
        d = res["arms"][a]
        d["mastered"].append(int(s is not None)); d["steps"].append(s); d["compute"].append(net.compute)
        for k in KINDS:
            d[f"heldback_{k}"].append(net.acc(lparts[k][1]))
        d["heldback_all"].append(float(sum(net.acc(lparts[k][1]) * len(lparts[k][1]) for k in KINDS) / sum(len(lparts[k][1]) for k in KINDS)))
    print("seed", seed, {a: (res["arms"][a]["mastered"][-1], round(res["arms"][a]["heldback_add"][-1], 2)) for a in names}, flush=True)
for a, d in res["arms"].items():
    print(f"{a:10s} mastered {np.mean(d['mastered']):.2f}  " + "  ".join(f"{k} {np.mean(d['heldback_'+k]):.2f}" for k in KINDS + ["all"]))
print(reg8.report(ID, res, "Held-back accuracy is on the last symbol given the true earlier symbols, at the step the training sentences were all right (or at the cap if they never were). The stream arms and the fixed-position arms use different random thirds of the sentences (the split function is the same).", dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_dry_results.json" if args.dry else "_results.json"), "w"))
