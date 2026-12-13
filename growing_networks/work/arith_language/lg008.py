"""lg008: the milestone ratio again, with weight decay allowed on both sides and each side tuned the same way (tune1/tune2/tune3, tune_seq3).
Designs: one network on all five kinds mixed; five separate networks; one network taught the kinds in turn (weights open, a mixed lesson only when slipped).
Run: taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg008.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *
from seq import sequential
import reg7

ID = "lg008-milestone-ratio-with-decay"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(7300, 7310)))
args = ap.parse_args()
P = reg7.picks3(min_ok=5)
ts = json.load(open(__file__.replace("lg008.py", "tune_seq3_results.json")))
bs = min((v[1], k) for k, v in ts.items() if v[0] >= 5)
SH, SLR, SWD = [float(x) for x in bs[1].split(",")]
SH = int(SH)
D, CAP = 4, 12000
print("picks (median compute, hidden, lr, decay):", P, "sequential:", bs)
pred = {"all": [
    {"measure": "mastered", "arm": "one", "is": ">=", "value": 1, "stat": "min"},
    {"measure": "mastered", "arm": "separate", "is": ">=", "value": 1, "stat": "min"},
    {"measure": "ratio", "arm": "ratio", "is": "<", "value": 1.0},
    {"measure": "ratio", "arm": "ratio_seq", "is": "<", "value": 1.0},
]}
reg7.register(ID, "With weight decay allowed and sizes, rates and decay chosen on tuning seeds for every design, what is the compute of one network for the five sentence kinds against five separate networks, and against one network taught the kinds in turn?",
    "Weight decay lets a network of about 4 hidden neurons master all five kinds (lg007), so the cost of the one network (20 hidden, memorising, in lg001b) should fall to about that of the five together or below.",
    pred, {"one": "one network, all 5 kinds mixed", "separate": "five networks, one per kind, compute and hidden neurons summed",
           "sequential": "one network taught less, next, max, sub, add in turn, weights open, mixed lesson only if an earlier kind slipped",
           "ratio": "per seed: one over separate", "ratio_seq": "per seed: sequential over separate"},
    KINDS, args.seeds, {"picks": {k: list(v) for k, v in P.items()}, "sequential": [SH, SLR, SWD], "cap": CAP, "embedding_dim": D},
    "taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg008.py", "growing_networks/work/arith_language/lg008.py", dry=args.dry, follows=["lg001b-reliable-sizes"])
res = {"arms": {a: {} for a in ["one", "separate", "sequential", "ratio", "ratio_seq"]}}
for a in ("one", "separate", "sequential"):
    for m in ("compute", "steps", "hidden", "mastered"):
        res["arms"][a][m] = []
res["arms"]["ratio"]["ratio"] = []
res["arms"]["ratio_seq"]["ratio"] = []
for seed in args.seeds:
    rows = all_rows(KINDS)
    _, h, lr, wd = P["all"]
    net = Net(h, D, np.random.default_rng(seed), classes_of(rows))
    s = net.train(rows, CAP, lr, wd=wd)
    one = dict(compute=net.compute, steps=s if s is not None else CAP, hidden=h, mastered=int(s is not None))
    sep = dict(compute=0.0, steps=0, hidden=0, mastered=1)
    for i, k in enumerate(KINDS):
        r = all_rows([k])
        _, hk, lrk, wdk = P[k]
        n = Net(hk, D, np.random.default_rng(seed * 10 + i), classes_of(r))
        sk = n.train(r, CAP, lrk, wd=wdk)
        sep["compute"] += n.compute
        sep["steps"] += sk if sk is not None else CAP
        sep["hidden"] += hk
        sep["mastered"] &= int(sk is not None)
    nq, sq, okq = sequential(SH, D, np.random.default_rng(seed), SLR, CAP, wd=SWD)
    seq = dict(compute=nq.compute, steps=sq, hidden=SH, mastered=int(okq))
    for a, d in (("one", one), ("separate", sep), ("sequential", seq)):
        for m in ("compute", "steps", "hidden", "mastered"):
            res["arms"][a][m].append(d[m])
    res["arms"]["ratio"]["ratio"].append(one["compute"] / sep["compute"])
    res["arms"]["ratio_seq"]["ratio"].append(seq["compute"] / sep["compute"])
    print(seed, one, seq, sep, flush=True)
rt, rs = np.array(res["arms"]["ratio"]["ratio"]), np.array(res["arms"]["ratio_seq"]["ratio"])
print("one/separate median %.2f below 1 on %d of %d; sequential/separate median %.2f below 1 on %d of %d" % (np.median(rt), (rt < 1).sum(), len(rt), np.median(rs), (rs < 1).sum(), len(rs)))
print(reg7.report(ID, res, "Ratios are per seed compute over the sum of the five separate networks. Picks %s; sequential %s." % (P, bs), dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_results.json"), "w"))
