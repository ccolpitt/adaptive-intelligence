"""lg003 (held-back sentences) and lg004 (what the symbol vectors hold), one training run per seed serves both.
A third of the sentences of each kind is held back (a different third per seed); the network is trained on the other two thirds
until every trained sentence is right, then tested on the held-back ones.
Run: taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg003.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *
import reg7

ID3, ID4 = "lg003-held-back-sentences", "lg004-what-the-vectors-hold"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(7200, 7210)))
args = ap.parse_args()
P = reg7.picks()
D, CAP = 4, 20000
H1, LR1 = P["all"][1], P["all"][2]
NETS = {"one": (H1, LR1), "one_wide": (48, 0.1)}
digs = list(range(8))


def digits_pair(kind, r):
    if kind == "next":
        return (r[1],)
    return (r[1], r[2]) if kind == "max" else (r[0], r[2])


def baselines(kind, tr, hb):
    out = {}
    ans = tr[:, 3]
    common = np.bincount(ans).argmax()
    out["common"] = float((hb[:, 3] == common).mean())
    trk = [digits_pair(kind, r) for r in tr]
    near, swap = [], []
    for r in hb:
        d = digits_pair(kind, r)
        dist = np.array([sum(abs(x - y) for x, y in zip(d, t)) for t in trk])
        cand = ans[dist == dist.min()]
        near.append(np.bincount(cand).argmax() == r[3])
        if kind in ("add", "max"):
            sw = d[::-1]
            hit = [i for i, t in enumerate(trk) if tuple(t) == tuple(sw)]
            if hit:
                swap.append(ans[hit[0]] == r[3])
            else:
                swap.append(near[-1])
    out["nearest"] = float(np.mean(near))
    if kind in ("add", "max"):
        out["swapped"] = float(np.mean(swap))
    return out


def vec_stats(E, rng):
    Ed = E[:8]
    pairs = [(i, j) for i in digs for j in digs if i < j]
    dv = np.array([abs(i - j) for i, j in pairs], float)
    de = np.array([np.linalg.norm(Ed[i] - Ed[j]) for i, j in pairs])
    rho = spearman(dv, de)
    null = []
    for _ in range(300):
        p = rng.permutation(8)
        null.append(spearman(np.array([abs(p[i] - p[j]) for i, j in pairs], float), de))
    C = Ed - Ed.mean(0)
    u, s, vt = np.linalg.svd(C, full_matrices=False)
    pc1 = abs(spearman(np.arange(8), C @ vt[0]))
    ops = E[9:14]
    dd = np.mean([np.linalg.norm(Ed[i] - Ed[j]) for i, j in pairs])
    od = np.mean([np.linalg.norm(o - x) for o in ops for x in Ed])
    oo = np.mean([np.linalg.norm(ops[i] - ops[j]) for i in range(5) for j in range(i + 1, 5)])
    allv = np.concatenate([Ed, ops])
    lab = [0] * 8 + [1] * 5
    nn_ok = []
    for i in range(13):
        d = np.linalg.norm(allv - allv[i], axis=1)
        d[i] = np.inf
        nn_ok.append(lab[int(d.argmin())] == lab[i])
    return dict(rho=rho, null95=float(np.quantile(null, 0.95)), above=int(rho > np.quantile(null, 0.95)), pc1=pc1,
                op_to_digit_over_digit_to_digit=float(od / dd), nn_same_class=float(np.mean(nn_ok)))


pred3 = {"all": [
    {"measure": "hb:add", "arm": "one", "is": ">", "value": 0.15, "stat": "mean"},
    {"measure": "hb:add", "arm": "one", "is": ">", "than_arm": "base_common", "times": 2.0, "stat": "mean"},
    {"measure": "hb:less", "arm": "one", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "hb:max", "arm": "one", "is": ">", "than_arm": "base_common", "times": 2.0, "stat": "mean"},
    {"measure": "hb:add", "arm": "one", "is": ">", "than_arm": "base_swapped", "times": 1.0, "stat": "mean"},
]}
arms3 = {"one": f"one network, all kinds mixed, hidden {H1}, lr {LR1}, trained on two thirds of each kind",
         "one_wide": "same with 48 hidden neurons (more room to memorise)",
         "separate": "one network per kind, each at its own tuned size, trained on two thirds of that kind",
         "base_common": "the commonest answer among trained sentences of that kind",
         "base_nearest": "the answer of the nearest trained sentence (city-block distance of the digits, same kind)",
         "base_swapped": "for add and max only: the answer of the swapped pair if trained, else the nearest"}
reg7.register(ID3, "Trained on two thirds of the sentences of each kind, how many of the held-back third does one network answer, beside the commonest answer, the nearest trained sentence, and (for add) a + b = b + a? Round six figure to beat from symbols alone: 0.15.",
    "Digit vectors that carry order let the network answer sentences it has not seen for kinds that need order (less, add, sub, next, max). Memorising networks will not.",
    pred3, arms3, KINDS, args.seeds, {"cap": CAP, "embedding_dim": D, "hold_back": "a third of each kind, different per seed (next: 2 of 7 sentences)"},
    "taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg003.py", "growing_networks/work/arith_language/lg003.py", dry=args.dry, follows=["lg001-one-network-all-kinds"])
pred4 = {"all": [
    {"measure": "rho", "arm": "trained", "is": ">=", "value": 0.5},
    {"measure": "rho", "arm": "trained", "is": ">", "than_arm": "init", "times": 1.0},
    {"measure": "above", "arm": "trained", "is": ">=", "value": 1, "stat": "mean"},
    {"measure": "nn_same_class", "arm": "trained", "is": ">=", "value": 0.8},
]}
reg7.register(ID4, "After training on all kinds, are the digit vectors in order of value (rank correlation between difference in value and distance between vectors), and are the operator symbols apart from the digits?",
    "Since less, add, sub, next and max all need order, the digit vectors should line up by value; operator symbols, used in a different slot for a different job, should sit apart (each symbol's nearest neighbour is of its own class: digit or operator).",
    pred4, {"trained": "vectors of the network 'one' of lg003 after training", "init": "the same network's vectors before training"},
    KINDS, args.seeds, {"permutation_null": "300 shuffles of digit labels; above = rho beyond the 95th percentile"},
    "taskset -c 4 .venv/bin/python growing_networks/work/arith_language/lg003.py", "growing_networks/work/arith_language/lg003.py", dry=args.dry, follows=[ID3])

r3 = {"arms": {a: {} for a in arms3}}
r4 = {"arms": {"trained": {}, "init": {}}}
def put(r, arm, m, v):
    r["arms"][arm].setdefault(m, []).append(v)
pic = None
for seed in args.seeds:
    rng = np.random.default_rng(seed)
    parts = {k: split(sentences(k), np.random.default_rng(seed * 10 + i)) for i, k in enumerate(KINDS)}
    tr_all = np.concatenate([parts[k][0] for k in KINDS])
    hb_all = {k: parts[k][1] for k in KINDS}
    for arm, (h, lr) in NETS.items():
        net = Net(h, D, np.random.default_rng(seed), classes_of(all_rows(KINDS)))
        E0 = net.E.copy()
        s = net.train(tr_all, CAP, lr)
        put(r3, arm, "mastered_train", int(s is not None))
        tot = 0
        for k in KINDS:
            a = net.acc(hb_all[k])
            put(r3, arm, "hb:" + k, a)
            tot += a * len(hb_all[k])
        put(r3, arm, "hb:all", tot / sum(len(v) for v in hb_all.values()))
        if arm == "one":
            for nm, E in (("trained", net.E), ("init", E0)):
                for m, v in vec_stats(E, rng).items():
                    put(r4, nm, m, v)
            if pic is None:
                pic = net.E.copy()
    ok, tot = 1, 0
    for i, k in enumerate(KINDS):
        h, lr = P[k][1], P[k][2]
        tr, hb = parts[k]
        net = Net(h, D, np.random.default_rng(seed * 10 + i), classes_of(all_rows([k])))
        s = net.train(tr, CAP, lr)
        ok &= int(s is not None)
        # held-back sentences whose answer symbol never occurs in training cannot be answered by a net without that output
        put(r3, "separate", "hb:" + k, net.acc(hb) if True else 0)
        tot += net.acc(hb) * len(hb)
        b = baselines(k, tr, hb)
        put(r3, "base_common", "hb:" + k, b["common"])
        put(r3, "base_nearest", "hb:" + k, b["nearest"])
        if "swapped" in b:
            put(r3, "base_swapped", "hb:" + k, b["swapped"])
    put(r3, "separate", "mastered_train", ok)
    put(r3, "separate", "hb:all", tot / sum(len(v) for v in hb_all.values()))
    print("seed", seed, {a: round(float(np.mean(r3["arms"][a]["hb:add"])), 2) for a in ("one", "one_wide", "separate", "base_common", "base_nearest")}, flush=True)
# base arms need the 'add' etc. measures under the names used in predictions
for k in ("add", "max"):
    pass
for a in ("base_common", "base_nearest", "base_swapped"):
    ml = [m for m in r3["arms"][a]]
    print(a, {m: round(float(np.mean(r3["arms"][a][m])), 3) for m in ml})
for a in ("one", "one_wide", "separate"):
    print(a, {m: round(float(np.mean(v)), 3) for m, v in r3["arms"][a].items()})
for a in ("trained", "init"):
    print(a, {m: round(float(np.mean(v)), 3) for m, v in r4["arms"][a].items()})
print(reg7.report(ID3, r3, "Mean over seeds of the share of held-back sentences answered right. Chance among the answers of a kind: less 0.5, others about 1/8 to 1/15.", dry=args.dry))
print(reg7.report(ID4, r4, "Statistics of the 8 digit vectors and 5 operator vectors of network 'one'.", dry=args.dry))
json.dump({"r3": r3, "r4": r4}, open(__file__.replace(".py", "_results.json"), "w"))
# a small table and a picture of the first seed's vectors
Ed = pic[:8] - pic[:8].mean(0)
u, s, vt = np.linalg.svd(Ed, full_matrices=False)
allv = pic[:14] - pic[:8].mean(0)
xy = allv @ vt[:2].T
names = [str(i) for i in range(8)] + ["<", "+", "-", "next", "max"]
with open(__file__.replace("lg003.py", "vectors_table.md"), "w") as f:
    f.write(f"Seed {args.seeds[0]}, network 'one' after training. Coordinates on the first two principal directions of the digit vectors; first coordinate scaled so the digits span -1 to +1.\n\n| symbol | first | second |\n|---|---|---|\n")
    sc = np.abs(xy[:8, 0]).max()
    for n_, (x, y) in zip(names, xy):
        f.write(f"| {n_} | {x / sc:+.2f} | {y / sc:+.2f} |\n")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 4))
    for n_, (x, y) in zip(names, xy):
        plt.text(x, y, n_, ha="center", va="center", color="C0" if n_.isdigit() else "C3", fontsize=12)
    plt.xlim(xy[:, 0].min() * 1.2 - .1, xy[:, 0].max() * 1.2 + .1); plt.ylim(xy[:, 1].min() * 1.2 - .1, xy[:, 1].max() * 1.2 + .1)
    plt.title("symbol vectors, first two principal directions of the digits"); plt.savefig(__file__.replace("lg003.py", "vectors.png"), dpi=100)
except Exception as e:
    print("no picture", e)
