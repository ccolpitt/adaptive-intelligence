"""lg011: a new symbol. After training on digits 0..7, symbol 8 is shown in a few 'less' and 'next' sentences only
(only its own vector may change). Can the network then do sums, differences and maxima with 8?
Run: taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg011.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *
import reg7

ID = "lg011-a-new-symbol-small-net-with-decay"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(7500, 7510)))
args = ap.parse_args()
P = reg7.picks()
D, CAP, STEPS8 = 4, 8000, 3000
H, LR, WD = 4, 0.03, 0.01
LR8 = 0.05
rows_all = all_rows(KINDS)
CLS = classes_of(rows_all)          # 0..14, T, F


def with8():
    less = [(a, 9, b, T if a < b else F) for a in range(9) for b in range(9) if 8 in (a, b)]
    nxt = [(12, 7, 14, 8), (12, 8, 14, 9)]
    add = [(a, 10, b, a + b) for a in range(9) for b in range(9) if 8 in (a, b) and a + b <= 14]
    sub = [(8, 11, b, 8 - b) for b in range(9)]
    mx = [(13, a, b, max(a, b)) for a in range(9) for b in range(9) if 8 in (a, b)]
    return {k: np.array(v) for k, v in dict(less=less, next=nxt, add=add, sub=sub, max=mx).items()}


W8 = with8()
TESTS = ["add", "sub", "max"]


def nearest_base(kind, rows):
    """Treat 8 as the trained digit 7, look the answer up in the trained sentences."""
    tr = sentences(kind)
    ok = []
    for r in rows:
        q = np.where(r[:3] == 8, 7, r[:3])
        hit = [t for t in tr if (t[:3] == q).all()]
        ok.append(bool(hit) and hit[0][3] == r[3])
    return float(np.mean(ok))


ARMS = {"none": "no lesson; the vector of 8 stays at its random start",
        "less_next": "8 shown in 'less' and 'next' sentences only (only the vector of 8 learned)",
        "less_only": "8 shown in 'less' sentences only",
        "next_only": "8 shown in 'next' sentences only",
        "shuffled": "control: the same 'less' and 'next' sentences with shuffled answers",
        "add_shown": "reference, not a fair arm: 8 also shown in a third of its own sums (tested on the rest)",
        "base_common": "the commonest answer among trained sentences of that kind",
        "base_nearest": "treat 8 as 7 and use the trained answer"}
pred = {"all": [
    {"measure": "add", "arm": "less_next", "is": ">", "than_arm": "shuffled", "times": 2.0, "stat": "mean"},
    {"measure": "add", "arm": "less_next", "is": ">", "than_arm": "none", "times": 1.5, "stat": "mean"},
    {"measure": "add", "arm": "less_next", "is": ">", "than_arm": "base_common", "times": 2.0, "stat": "mean"},
    {"measure": "add", "arm": "less_next", "is": ">=", "value": 0.25, "stat": "mean"},
]}
reg7.register(ID, "After training on digits 0 to 7, if the symbol 8 is shown only in a few 'less' and 'next' sentences, can the network do sums, differences and maxima with 8?",
    "If the vector of 8 is placed beyond 7 on the same line that orders the other digits, the sum, difference and max circuits, which read that line, should work on 8 without being shown any such sentence.",
    pred, ARMS, KINDS, args.seeds, {"hidden": H, "lr": LR, "weight_decay": WD, "steps_for_8": STEPS8, "lr_for_8": LR8, "embedding_dim": D,
                                    "tests": "sums 8+b and b+8 with answer up to 14 (14 sentences), 8-b (9), max with 8 (17)"},
    "taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg011.py", "growing_networks/work/arith_language/lg011.py", dry=args.dry, follows=["lg005-a-new-symbol", "lg007-all-kinds-small-with-decay"])
res = {"arms": {a: {} for a in ARMS}}
def put(arm, m, v):
    res["arms"][arm].setdefault(m, []).append(v)
emask = np.zeros(V); emask[8] = 1
for seed in args.seeds:
    base = Net(H, D, np.random.default_rng(seed), CLS)
    s = base.train(rows_all, CAP, LR, wd=WD)
    put("none", "mastered_base", int(s is not None))
    teach = {"less_next": np.concatenate([W8["less"], W8["next"]]), "less_only": W8["less"], "next_only": W8["next"]}
    sh = teach["less_next"].copy()
    sh[:, 3] = sh[np.random.default_rng(seed).permutation(len(sh)), 3]
    teach["shuffled"] = sh
    # a third of 8's sums shown for the reference arm
    addrows = W8["add"]
    idx = np.random.default_rng(seed + 5).permutation(len(addrows))
    shown, rest = addrows[idx[:len(addrows) // 3]], addrows[idx[len(addrows) // 3:]]
    teach["add_shown"] = np.concatenate([teach["less_next"], shown])
    for arm in ["none", "less_next", "less_only", "next_only", "shuffled", "add_shown"]:
        net = Net(H, D, np.random.default_rng(seed), CLS)
        for p in Net.NAMES:
            setattr(net, p, getattr(base, p).copy())
        if arm != "none":
            tt = teach[arm]
            st = net.train(tt, STEPS8, LR8, stop=True, train=["E"], emask=emask)
            put(arm, "taught_mastered", int(st is not None))
            put(arm, "taught_acc", net.acc(tt))
        for k in TESTS:
            rows = W8[k]
            if arm == "add_shown" and k == "add":
                rows = rest
            put(arm, k, net.acc(rows))
        put(arm, "less_with_8", net.acc(W8["less"]))
        put(arm, "old_kinds", net.acc(rows_all))
    for k in TESTS:
        tr = sentences(k)
        c = np.bincount(tr[:, 3]).argmax()
        put("base_common", k, float((W8[k][:, 3] == c).mean()))
        put("base_nearest", k, nearest_base(k, W8[k]))
    print("seed", seed, {a: round(res["arms"][a]["add"][-1], 2) for a in ARMS}, flush=True)
for a in ARMS:
    print(f"{a:12s}", {m: round(float(np.mean(v)), 3) for m, v in res["arms"][a].items()})
print(reg7.report(ID, res, "Mean over seeds of the share of sentences with 8 answered right (add 14 sentences, sub 9, max 17). Chance among about 15 numbers is about 0.07.", dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_results.json"), "w"))
