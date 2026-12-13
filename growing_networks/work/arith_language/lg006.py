"""lg006: is the failure on held-back sums (lg003) only a matter of network size or lack of weight decay?
Held-back accuracy on 'add' (digits 0..7, a third of the 64 sums held back, different third per seed) for add alone at
several sizes, with and without weight decay on the vectors and slot weights, and for all kinds together with weight decay.
Run: taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg006.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *
import reg7

ID = "lg006-held-back-sums-size-and-decay"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(7200, 7210)))
args = ap.parse_args()
D, CAP = 4, 6000
ARMS = {}
for h in (2, 4, 8, 20):
    for wd in (0.0, 0.01):
        ARMS[f"add_h{h}_wd{wd}"] = f"add alone, {h} hidden, weight decay {wd}, lr 0.03, up to {CAP} steps, stopped when the trained sums are all right"
ARMS["all_h20_wd0.01"] = "all kinds, 20 hidden, weight decay 0.01, lr 0.03"
ARMS["all_h48_wd0.01"] = "all kinds, 48 hidden, weight decay 0.01, lr 0.03"
ARMS["base_common"] = "commonest trained answer for sums"
pred = {"all": [{"measure": "hb_add", "arm": a, "is": "<", "value": 0.25, "stat": "mean"} for a in ARMS if a.startswith(("add_", "all_"))]}
reg7.register(ID, "Is the near-chance accuracy on held-back sums (lg003, 0.04) just a matter of network size or lack of weight decay?",
    "No: the vectors order the digits (lg004) but the sums are not read off that order from symbols alone, as in round six (0.08 to 0.15 from symbols alone), so no size or small weight decay will lift the mean over seeds above 0.25.",
    pred, ARMS, ["add"], args.seeds, {"cap": CAP, "lr": 0.03, "embedding_dim": D},
    "taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg006.py", "growing_networks/work/arith_language/lg006.py", dry=args.dry, follows=["lg003-held-back-sentences"])
res = {"arms": {a: {"hb_add": [], "mastered": []} for a in ARMS}}
for seed in args.seeds:
    parts = {k: split(sentences(k), np.random.default_rng(seed * 10 + i)) for i, k in enumerate(KINDS)}
    tr, hb = parts["add"]
    for a in ARMS:
        if a == "base_common":
            res["arms"][a]["hb_add"].append(float((hb[:, 3] == np.bincount(tr[:, 3]).argmax()).mean()))
            res["arms"][a]["mastered"].append(1)
            continue
        if a.startswith("add_"):
            h, wd = int(a.split("_")[1][1:]), float(a.split("wd")[1])
            net = Net(h, D, np.random.default_rng(seed), classes_of(all_rows(["add"])))
            s = net.train(tr, CAP, 0.03, wd=wd)
        else:
            h, wd = int(a.split("_")[1][1:]), 0.01
            trall = np.concatenate([parts[k][0] for k in KINDS])
            net = Net(h, D, np.random.default_rng(seed), classes_of(all_rows(KINDS)))
            s = net.train(trall, CAP, 0.03, wd=wd)
        res["arms"][a]["hb_add"].append(net.acc(hb))
        res["arms"][a]["mastered"].append(int(s is not None))
    print("seed", seed, flush=True)
for a in ARMS:
    print(f"{a:18s} hb_add mean {np.mean(res['arms'][a]['hb_add']):.3f} max {np.max(res['arms'][a]['hb_add']):.2f} trained-to-mastery {np.mean(res['arms'][a]['mastered']):.1f}")
print(reg7.report(ID, res, "hb_add = share of held-back sums right, at the step the trained sums were mastered or at the cap if not; the prediction uses the mean over seeds.", dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_results.json"), "w"))
