"""at002: held-back sentences. A third of each of the five kinds held back (a different third per seed); the network is trained on the rest until every
training sentence's last symbol is right, and asked the held-back ones. Attention step (shared scoring circuit), attention with separate
scoring weights per slot, and the plain window, at fixed sizes 4, 8 and 24 hidden neurons with weight decay 0.01, and grown from one neuron
(decay 0.01, wait 200 steps before adding, stop at the first size that fits). Round eight: window 0.03 (room) and 0.28 (4 neurons) on sums.
Run: taskset -c 3 .venv/bin/python growing_networks/work/attend/at002.py [--dry] [--seeds ...]"""
import sys, json, argparse
sys.dont_write_bytecode = True
import numpy as np
D = __file__.rsplit("/", 1)[0]
sys.path.insert(0, D)
from att import *
from grow import *
import reg9
from settings import ATT, WIN

ID = "at002-heldback-attention"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(9600, 9610)))
args = ap.parse_args()
CAP, LR, WD = 8000, 0.03, 0.01
AKW = dict(heads=ATT["H"], dk=ATT["dk"], lag=ATT["lag"], qscale=ATT["qs"])
ARMS = {}
for h in (4, 8, 24):
    ARMS[f"att_h{h}"] = dict(h=h, kw=AKW)
    ARMS[f"win_h{h}"] = dict(h=h, kw=dict(heads=0, win=True))
ARMS["att_sep_h8"] = dict(h=8, kw=AKW | dict(sep=True)); ARMS["att_sep_h24"] = dict(h=24, kw=AKW | dict(sep=True))
ARMS["att_grown"] = dict(h=1, kw=AKW, grow=True)
ARMS["win_grown"] = dict(h=1, kw=dict(heads=0, win=True), grow=True, win=True)
ARMS["att_sep_grown"] = dict(h=1, kw=AKW | dict(sep=True), grow=True)
pred = {"all": [
    {"measure": "mastered", "arm": "att_grown", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "hb_add", "arm": "att_h24", "is": "<=", "value": 0.10, "stat": "mean"},
    {"measure": "hb_add", "arm": "att_grown", "is": ">", "than_arm": "win_grown", "times": 1.2, "stat": "mean"},
    {"measure": "hb_add", "arm": "att_sep_grown", "is": "<", "than_arm": "att_grown", "times": 0.8, "stat": "mean"},
]}
reg9.register(ID, "How many held-back sentences (a third of each kind) does a network with an attention step answer, at several sizes and grown from one neuron with weight decay, against the plain window and against separate scoring weights per slot?",
    "Round eight: a window network with room memorises (0.03 of held-back sums) and a squeezed one answers some (0.28 at 4 neurons). An attention step reads the first and second number through the same shares whatever their distance, which a window cannot do, so a grown attention network may answer more held-back sums (at least 1.2 times the grown window). With room it still memorises (0.10 or less). Separate scoring weights per slot remove the reuse and should answer fewer held-back sums (below 0.8 times the shared version).",
    pred, {a: json.dumps(v) for a, v in ARMS.items()}, ["less", "add", "sub", "next", "max"], args.seeds,
    {"cap_steps": CAP, "lr": LR, "weight_decay": WD, "wait_before_adding": 200, "embedding_dim": 4, "window": 4, "heads": ATT["H"], "loss": "last symbol only"},
    "taskset -c 3 .venv/bin/python growing_networks/work/attend/at002.py", "growing_networks/work/attend/at002.py", dry=args.dry,
    follows=["at001-attention-learns-the-language", "sq006-grow-with-decay"])
MEAS = ["mastered", "steps", "compute", "hidden", "stored", "hb_all"] + [f"hb_{k}" for k in KINDS]
res = {"arms": {a: {m: [] for m in MEAS} for a in ARMS}}
cls = sorted(set(all_rows(KINDS)[:, -1].tolist()) | set(range(22)) | {TT, FF})
cls = ANSWERS
for seed in args.seeds:
    tr, hb, ktr, khb = split_by_kind(KINDS, np.random.default_rng(seed))
    ids, y = make_windows(tr, 4); hids, hy = make_windows(hb, 4)
    for a, c in ARMS.items():
        net = Net(c["h"], 4, np.random.default_rng(seed), cls, 4, **c["kw"])
        if c.get("grow"):
            s = grow_neurons(net, ids, y, LR, WD, win=c.get("win", False), cap=CAP)
        else:
            s = net.train(ids, y, CAP, LR, WD)
        d = res["arms"][a]
        d["mastered"].append(int(s is not None)); d["steps"].append(s); d["compute"].append(net.compute if s is not None else None)
        d["hidden"].append(net.h); d["stored"].append(net.stored())
        ok = net.predict(hids) == hy
        d["hb_all"].append(float(ok.mean()))
        for k in KINDS: d[f"hb_{k}"].append(float(ok[khb == k].mean()))
    print("seed", seed, {a: (res["arms"][a]["hidden"][-1], round(res["arms"][a]["hb_add"][-1], 2)) for a in ARMS}, flush=True)
for a, d in res["arms"].items():
    print(f"{a:14s} mastered {np.mean(d['mastered']):.1f} hidden {np.mean(d['hidden']):.1f} " + " ".join(f"{k} {np.mean(d['hb_'+k]):.2f}" for k in KINDS))
print(reg9.report(ID, res, "hb_<kind> = share of the held-back sentences of that kind whose last symbol is right (a run that never fitted is scored as it stands, with mastered 0). hidden = number of hidden neurons at the end. Compute = multiply-adds to the first fit; None if never fitted.", dry=args.dry))
json.dump(res, open(D + "/" + ("at002_dry_results.json" if args.dry else "at002_results.json"), "w"))
