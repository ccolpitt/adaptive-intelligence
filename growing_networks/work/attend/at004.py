"""at004: what the shares look like. Train the attention network of at001 (shared scoring circuit, window 4, 3 heads) on the 235 sentences, on new seeds, and for the
64 addition sentences a + b = c read the share each head gives to each window slot at the moment the answer is predicted (slot 0 '=', slot 1 b, slot 2 '+', slot 3 a).
Run: taskset -c 3 .venv/bin/python growing_networks/work/attend/at004.py [--dry] [--seeds ...]"""
import sys, json, argparse
sys.dont_write_bytecode = True
import numpy as np
D = __file__.rsplit("/", 1)[0]
sys.path.insert(0, D)
from att import *
import reg9
from settings import ATT

ID = "at004-what-the-shares-look-like"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(9400, 9412)))
args = ap.parse_args()
CAP = 6000
pred = {"all": [
    {"measure": "peak_share", "arm": "att", "is": ">=", "value": 0.6, "stat": "median"},
    {"measure": "digit_share", "arm": "att", "is": ">=", "value": 0.5, "stat": "median"},
    {"measure": "heads_covering_roles", "arm": "att", "is": ">=", "value": 2, "stat": "median"},
]}
reg9.register(ID, "When a network with an attention step predicts the answer of a sum, which earlier symbols get the weight?",
    "If the heads do what a person would build, one finds each number. Then, for addition sentences, some head puts at least 0.6 of its mean share on one slot (the first number, the second number or the operator), the two number slots together get at least half of the share summed over heads and averaged, and at least 2 of the 3 roles (first number, second number, operator) are each the main slot of some head. Heads are not tied to roles across seeds, so I expect the table to differ by seed.",
    pred, {"att": json.dumps(ATT)}, ["less", "add", "sub", "next", "max"], args.seeds,
    {"cap_steps": CAP, "window": 4, "embedding_dim": 4, "loss": "last symbol only"},
    "taskset -c 3 .venv/bin/python growing_networks/work/attend/at004.py", "growing_networks/work/attend/at004.py", dry=args.dry,
    follows=["at001-attention-learns-the-language"])
S = all_rows(KINDS); ids, y = make_windows(S, 4)
kinds = np.array([k for k in KINDS for _ in range(len(sentences(k)))])
res = {"arms": {"att": {"mastered": [], "peak_share": [], "digit_share": [], "heads_covering_roles": []}}, "tables": {}}
ROLE = {0: "=", 1: "b", 2: "op", 3: "a"}
d = res["arms"]["att"]
for seed in args.seeds:
    net = Net(ATT["h"], 4, np.random.default_rng(seed), ANSWERS, 4, heads=ATT["H"], dk=ATT["dk"], lag=ATT["lag"], qscale=ATT["qs"])
    s = net.train(ids, y, CAP, ATT["lr"])
    d["mastered"].append(int(s is not None))
    sh = net.shares(ids)
    tab = {}
    for k in KINDS:
        tab[k] = [np.round(h_[kinds == k].mean(0), 3).tolist() for h_ in sh]
    res["tables"][str(seed)] = tab
    add = tab["add"]
    d["peak_share"].append(max(max(r) for r in add))
    d["digit_share"].append(float(np.mean([r[1] + r[3] for r in add])))
    d["heads_covering_roles"].append(len({int(np.argmax(r)) for r in add if max(r) >= 0.4} & {1, 2, 3}))
    print("seed", seed, "mastered", s, "add shares per head [=, b, op, a]:", add, flush=True)
print({m: float(np.median(v)) for m, v in d.items()})
print(reg9.report(ID, res, "Shares are for the 64 addition sentences at the moment the answer is predicted, averaged over sentences; slots are [= just read, b, +, a]; one row per head. peak_share = the largest mean share any head gives any slot; digit_share = the mean over heads of the share on the two number slots; heads_covering_roles = how many of the three roles (b, op, a) are the main slot (share at least 0.4) of some head. Includes seeds that did not fit within 6000 steps (see mastered).", dry=args.dry))
json.dump(res, open(D + "/" + ("at004_dry_results.json" if args.dry else "at004_results.json"), "w"))
