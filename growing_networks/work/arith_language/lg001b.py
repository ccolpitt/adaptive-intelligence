"""lg001: one network for all five sentence kinds against one network per kind (the milestone ratio for this language).
Run: taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg001b.py [--dry] [--seeds 7300 7301 ...]
Sizes and learning rates come from the tuning run tune1.py (seeds 7100-7104); evaluation seeds differ."""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *
import reg7

ID = "lg001b-reliable-sizes"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(7200, 7210)))
args = ap.parse_args()
P = reg7.picks(min_ok=5)
D, CAP = 4, 20000
print("tuned picks (median compute, hidden, lr):", P)
pred = {"all": [
    {"measure": "mastered", "arm": "one", "is": ">=", "value": 1, "stat": "min"},
    {"measure": "mastered", "arm": "separate", "is": ">=", "value": 1, "stat": "min"},
    {"measure": "ratio", "arm": "ratio", "is": "<", "value": 1.0},
    {"measure": "mastered", "arm": "sequential", "is": ">=", "value": 1, "stat": "min"},
    {"measure": "ratio", "arm": "ratio_seq", "is": "<", "value": 1.0},
]}
reg7.register(ID, "For the five sentence kinds (less, add, sub, next, max) on digits 0 to 7, does one network that learns all of them cost less compute than five networks, one per kind, each with its own size and learning rate chosen on tuning seeds?",
    "Sentences share the digit vectors and the hidden neurons, so one network should need less than the sum of five. Last round the whole task ladder was only about even (1.03), so this is a real test and not a certainty.",
    pred, {"one": "one network, all 5 kinds mixed, every sentence shown each step, until every sentence is right",
           "separate": "five networks, one per kind, each with its tuned size and rate; compute, steps and hidden neurons are summed",
           "ratio": "per seed: compute of one divided by compute of separate",
           "sequential": "one network (size of 'one') taught less, next, max, sub, add in turn, weights open, a mixed lesson only when an earlier kind has slipped",
           "ratio_seq": "per seed: compute of sequential divided by compute of separate"},
    KINDS, args.seeds, {"sequential_tuned": "32 hidden, lr 0.03", "max_steps_per_network": CAP, "embedding_dim": D, "tuned": {k: v for k, v in P.items()}},
    "taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg001b.py", "growing_networks/work/arith_language/lg001b.py", dry=args.dry)
from seq import sequential
res = {"arms": {a: {} for a in ["one", "separate", "ratio", "sequential", "ratio_seq"]}}
res["arms"]["ratio_seq"]["ratio"] = []
for a in ("one", "separate", "sequential"):
    for m in ("compute", "steps", "hidden", "mastered"):
        res["arms"][a][m] = []
res["arms"]["ratio"]["ratio"] = []
for seed in args.seeds:
    rows = all_rows(KINDS)
    _, h, lr = P["all"]
    net = Net(h, D, np.random.default_rng(seed), classes_of(rows))
    s = net.train(rows, CAP, lr)
    one = dict(compute=net.compute, steps=s if s is not None else CAP, hidden=h, mastered=int(s is not None))
    sep = dict(compute=0.0, steps=0, hidden=0, mastered=1)
    for i, k in enumerate(KINDS):
        r = all_rows([k])
        _, hk, lrk = P[k]
        n = Net(hk, D, np.random.default_rng(seed * 10 + i), classes_of(r))
        sk = n.train(r, CAP, lrk)
        sep["compute"] += n.compute
        sep["steps"] += sk if sk is not None else CAP
        sep["hidden"] += hk
        sep["mastered"] &= int(sk is not None)
    nq, sq, okq = sequential(32, D, np.random.default_rng(seed), 0.03, CAP)    # size and rate tuned in tune_seq.py
    seq = dict(compute=nq.compute, steps=sq, hidden=32, mastered=int(okq))
    for m in ("compute", "steps", "hidden", "mastered"):
        res["arms"]["sequential"][m].append(seq[m])
        res["arms"]["one"][m].append(one[m])
        res["arms"]["separate"][m].append(sep[m])
    res["arms"]["ratio"]["ratio"].append(one["compute"] / sep["compute"])
    res["arms"]["ratio_seq"]["ratio"].append(seq["compute"] / sep["compute"])
    print(seed, one, seq, sep, flush=True)
rt = np.array(res["arms"]["ratio"]["ratio"])
print("ratio median %.2f mean %.2f below 1 on %d of %d" % (np.median(rt), rt.mean(), (rt < 1).sum(), len(rt)))
rs = np.array(res["arms"]["ratio_seq"]["ratio"])
print("sequential ratio median %.2f below 1 on %d of %d" % (np.median(rs), (rs < 1).sum(), len(rs)))
print(reg7.report(ID, res, "Ratio = compute of the one network over the sum of the five. Below 1 on %d of %d seeds. Compute counts multiply-adds in forward, backward and mastery tests. Picks: %s" % ((rt < 1).sum(), len(rt), P), dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_results.json"), "w"))
