"""lg010: does teaching one sentence kind first make another cheaper to learn, or better on held-back sentences?
For each ordered pair (A, B) of the five kinds, a network of fixed size is taught A until every A sentence is right (weights left
open), then B (two thirds of B's sentences) until those are all right. Controls: B from nothing, and B after A with the
answers of A shuffled (same questions, same number of steps as the real A took).
Run: taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg010.py [--dry] [--seeds ...]"""
import sys, json, argparse, itertools
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *
import reg7

ID = "lg010-confirm-less-helps-add"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(7410, 7430)))
args = ap.parse_args()
P = reg7.picks()
D, CAP_A, CAP_B = 4, 5000, 5000
H_BIG, LR, WD = 4, 0.03, 0.01
SIZES = {"small": 4}
ALLC = list(range(NANS))
POOL = [f"{s}:{a}" for s in SIZES for a in ("fresh", "real", "shuffled")]
pred = {"all": [
    {"measure": "heldback_add_after_less", "arm": "small:real", "is": ">", "than_arm": "small:shuffled", "times": 1.0, "stat": "mean"},
    {"measure": "heldback_add_after_less", "arm": "small:real", "is": ">", "than_arm": "small:fresh", "times": 1.0, "stat": "mean"},
    {"measure": "heldback_add_after_less", "arm": "small:real", "is": ">", "than_arm": "small:fresh", "times": 1.5, "stat": "mean"},
    {"measure": "heldback_B", "arm": "small:real", "is": ">", "than_arm": "small:shuffled", "times": 1.0, "stat": "mean"},
]}
reg7.register(ID, "Does teaching one kind of sentence first (weights left open) make another kind need fewer steps, and answer more of its held-back sentences, than learning it from nothing or after a shuffled-answer lesson?",
    "If a kind such as 'less' orders the digit vectors, then a kind such as 'add' that needs the order should be learned faster and generalise better afterwards. A network that can memorise everything may hide this, so the network here is small (4 hidden neurons) and has weight decay 0.01, the setting where lg007 found held-back sums answered.",
    pred, {"fresh": "kind B from nothing", "real": "kind A to mastery, then B", "shuffled": "kind A with shuffled answers for as many steps as the real A took, then B"},
    [f"{a}>{b}" for a, b in itertools.permutations(KINDS, 2)], args.seeds,
    {"hidden": SIZES, "lr": LR, "cap_A": CAP_A, "cap_B": CAP_B, "embedding_dim": D, "pooled": "20 ordered pairs x seeds; heldback_B = accuracy on the third of B's sentences not trained on, at the step the rest were mastered"},
    "taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg010.py", "growing_networks/work/arith_language/lg010.py", dry=args.dry, follows=["lg009-pairs-small-net-with-decay"])
res = {"arms": {a: {"steps_B": [], "heldback_B": [], "mastered_B": [], "pair": [], "steps_A": []} for a in POOL}}
res["arms"]["small:real"]["heldback_add_after_less"] = []
res["arms"]["small:fresh"]["heldback_add_after_less"] = []
res["arms"]["small:shuffled"]["heldback_add_after_less"] = []
for seed in args.seeds:
    for ia, A in enumerate(KINDS):
        rowsA = sentences(A)
        for ib, B in enumerate(KINDS):
            if A == B:
                continue
            rng = np.random.default_rng(seed * 100 + ib)
            trB, hbB = split(sentences(B), rng)
            for sname, h in SIZES.items():
                sd = seed * 1000 + ia * 10 + ib
                # fresh
                net = Net(h, D, np.random.default_rng(sd), ALLC)
                sB = net.train(trB, CAP_B, LR, wd=WD)
                out = {"fresh": (sB, net.acc(hbB), None)}
                # real A first
                net = Net(h, D, np.random.default_rng(sd), ALLC)
                sA = net.train(rowsA, CAP_A, LR, wd=WD)
                nA = sA if sA is not None else CAP_A
                sB = net.train(trB, CAP_B, LR, wd=WD)
                out["real"] = (sB, net.acc(hbB), nA)
                # shuffled A
                net = Net(h, D, np.random.default_rng(sd), ALLC)
                sh = rowsA.copy()
                sh[:, 3] = sh[np.random.default_rng(sd + 1).permutation(len(sh)), 3]
                net.train(sh, nA, LR, stop=False, wd=WD)
                sB = net.train(trB, CAP_B, LR, wd=WD)
                out["shuffled"] = (sB, net.acc(hbB), nA)
                for a, (sB, hb, nn) in out.items():
                    d = res["arms"][f"{sname}:{a}"]
                    d["steps_B"].append(sB if sB is not None else CAP_B)
                    d["mastered_B"].append(int(sB is not None))
                    d["heldback_B"].append(hb)
                    d["pair"].append(f"{A}>{B}")
                    d["steps_A"].append(nn)
                    if sname == "small" and A == "less" and B == "add" and a in ("real", "shuffled", "fresh"):
                        d["heldback_add_after_less"].append(hb)
    print("seed", seed, flush=True)
tab = {}
for sname in SIZES:
    for a in ("fresh", "real", "shuffled"):
        d = res["arms"][f"{sname}:{a}"]
        for B in KINDS:
            for A in KINDS:
                if A == B:
                    continue
                idx = [i for i, p in enumerate(d["pair"]) if p == f"{A}>{B}"]
                tab[f"{sname}:{a}:{A}>{B}"] = (float(np.median([d["steps_B"][i] for i in idx])), float(np.mean([d["heldback_B"][i] for i in idx])), float(np.mean([d["mastered_B"][i] for i in idx])))
json.dump(tab, open(__file__.replace(".py", "_table.json"), "w"))
for sname in SIZES:
    print("size", sname, SIZES[sname])
    for a in ("fresh", "real", "shuffled"):
        d = res["arms"][f"{sname}:{a}"]
        print(f"  {a:9s} median steps_B {np.median(d['steps_B']):.0f}  mean heldback {np.mean(d['heldback_B']):.3f}  mastered {np.mean(d['mastered_B']):.2f}")
print(reg7.report(ID, res, "Pooled over 20 ordered pairs and the seeds; per-pair table in lg010_table.json. Steps are capped at %d for B (counted as the cap)." % CAP_B, dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_results.json"), "w"))
