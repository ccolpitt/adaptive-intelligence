"""lg007: with weight decay and a small hidden layer, does the one network for all kinds answer held-back sums (lg006 showed add alone can)?
Run: taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg007.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *
import reg7

ID = "lg007-all-kinds-small-with-decay"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(7200, 7210)))
args = ap.parse_args()
D, CAP, LR = 4, 8000, 0.03
GRID = [(h, wd) for h in (4, 8, 12) for wd in (0.01, 0.03)]
ARMS = {f"all_h{h}_wd{wd}": f"all kinds, {h} hidden, weight decay {wd}, lr {LR}, up to {CAP} steps, trained on two thirds" for h, wd in GRID}
pred = {"all": [
    {"measure": "mastered", "arm": "all_h8_wd0.01", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "hb:add", "arm": "all_h8_wd0.01", "is": ">", "value": 0.25, "stat": "mean"},
    {"measure": "hb:less", "arm": "all_h8_wd0.01", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "hb:add", "arm": "all_h8_wd0.01", "is": ">", "than_arm": "all_h12_wd0.01", "times": 1.0, "stat": "mean"},
]}
reg7.register(ID, "With weight decay and few hidden neurons, can one network that learns all five kinds answer held-back sums, as add alone does with 2 hidden neurons (lg006: 0.48)?",
    "Weight decay stops the memorising that made the 20-neuron network answer none of its held-back sums; with 8 neurons the network is small enough to hold the sum as a quantity, so add should be well above the 0.05 of the commonest answer, and a smaller network should do better than a larger one.",
    pred, ARMS, KINDS, args.seeds, {"cap": CAP, "lr": LR, "embedding_dim": D, "grid": "hidden 4, 8, 12 by weight decay 0.01, 0.03; decay on vectors and slot weights"},
    "taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg007.py", "growing_networks/work/arith_language/lg007.py", dry=args.dry, follows=["lg006-held-back-sums-size-and-decay"])
res = {"arms": {a: {} for a in ARMS}}
def put(a, m, v):
    res["arms"][a].setdefault(m, []).append(v)
for seed in args.seeds:
    parts = {k: split(sentences(k), np.random.default_rng(seed * 10 + i)) for i, k in enumerate(KINDS)}
    trall = np.concatenate([parts[k][0] for k in KINDS])
    for h, wd in GRID:
        a = f"all_h{h}_wd{wd}"
        net = Net(h, D, np.random.default_rng(seed), classes_of(all_rows(KINDS)))
        s = net.train(trall, CAP, LR, wd=wd)
        put(a, "mastered", int(s is not None))
        put(a, "train_acc", net.acc(trall))
        tot = 0
        for k in KINDS:
            acc = net.acc(parts[k][1])
            put(a, "hb:" + k, acc)
            tot += acc * len(parts[k][1])
        put(a, "hb:all", tot / sum(len(parts[k][1]) for k in KINDS))
    print("seed", seed, flush=True)
for a in ARMS:
    print(f"{a:16s}", {m: round(float(np.mean(v)), 3) for m, v in res["arms"][a].items()})
print(reg7.report(ID, res, "Held-back accuracy is taken at the step the trained sentences were all right, or at the cap if never.", dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_results.json"), "w"))
