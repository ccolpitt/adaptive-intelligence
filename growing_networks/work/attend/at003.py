"""at003: longer sentences. Teach two-term sums a + b = c (64 sentences, digits 0 to 7), then ask three-term sums a + b + c = d (512) with none shown (zero-shot);
then show an eighth (64) or two thirds (341) of the three-term sums and measure steps to get every shown sentence right and the share of the others right.
Window of 6 symbols (the three-term answer needs the symbol 5 back). Position codes for the keys: 'lin' (distance times one learned vector, defined at any
distance), 'onehot' (one learned vector per distance, zero until trained; unseen distances stay at zero). Plain window of 6 as the control.
Run: taskset -c 3 .venv/bin/python growing_networks/work/attend/at003.py [--dry] [--seeds ...]"""
import sys, json, argparse, copy
sys.dont_write_bytecode = True
import numpy as np
D = __file__.rsplit("/", 1)[0]
sys.path.insert(0, D)
from att import *
import reg9
from settings import ATT

ID = "at003-attention-longer-sentences"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(9700, 9710)))
args = ap.parse_args()
W, H, LR, CAP = 6, 24, 0.03, 3000
NETS = {"att_lin": dict(heads=ATT["H"], dk=ATT["dk"], lag="lin", qscale=ATT["qs"]),
        "att_onehot": dict(heads=ATT["H"], dk=ATT["dk"], lag="onehot", qscale=ATT["qs"]),
        "att_sep": dict(heads=ATT["H"], dk=ATT["dk"], lag="none", qscale=ATT["qs"], sep=True),
        "win6": dict(heads=0, win=True)}
FR = {"f8": 1 / 8, "f23": 2 / 3}
pred = {"all": [
    {"measure": "zero_shot", "arm": "att_lin_after2", "is": "<=", "value": 0.2, "stat": "mean"},
    {"measure": "zero_shot", "arm": "att_onehot_after2", "is": "<=", "value": 0.2, "stat": "mean"},
    {"measure": "zero_shot", "arm": "win6_after2", "is": "<=", "value": 0.2, "stat": "mean"},
    {"measure": "heldback_f8", "arm": "att_lin_after2", "is": ">", "than_arm": "win6_after2", "times": 1.5, "stat": "mean"},
    {"measure": "steps_f8", "arm": "att_lin_after2", "is": "<", "than_arm": "att_lin_scratch", "times": 0.8},
]}
arms = {f"{n}_{k}": f"{n}: {json.dumps(NETS[n])}, {k}" for n in NETS for k in ("scratch", "after2")}
reg9.register(ID, "After learning two-term sums, can a network with an attention step answer three-term sums it was never shown, and does it learn them from a few examples better than a plain window?",
    "A network answering a + b + c needs the sum of three numbers; taught only two-term sums its hidden layer has never been asked to add three. So zero-shot accuracy should stay near the commonest answer (below 0.2) even with a position code that extends to longer sentences. After a first lesson on two-term sums and with an eighth of the three-term sums shown, the attention network, which finds each number by its place in the sentence through one shared scoring circuit, should answer at least 1.5 times as many of the rest as the plain window of 6, and learn them in under 0.8 times the steps it needs from nothing.",
    pred, arms, ["add", "add3"], args.seeds,
    {"cap_steps": CAP, "lr": LR, "hidden": H, "window": W, "embedding_dim": 4, "loss": "last symbol only", "training fractions": "an eighth and two thirds of the 512 three-term sums"},
    "taskset -c 3 .venv/bin/python growing_networks/work/attend/at003.py", "growing_networks/work/attend/at003.py", dry=args.dry,
    follows=["at001-attention-learns-the-language", "sm004-longer-sentences"])
add3, add2 = sentences("add3"), sentences("add")
i3, y3 = make_windows(add3, W); i2, y2 = make_windows(add2, W)
common = float(np.bincount(y3).max() / len(y3))
res = {"commonest_answer_share": common, "arms": {a: {"zero_shot": [], "pre_steps": [], **{f"{m}_{f}": [] for f in FR for m in ("steps", "heldback")}} for a in arms}}
for seed in args.seeds:
    for n, kw in NETS.items():
        base = Net(H, 4, np.random.default_rng(seed), ANSWERS, W, **kw)
        pre = {"scratch": (base, None)}
        n2 = copy.deepcopy(base); s2 = n2.train(i2, y2, CAP, LR); pre["after2"] = (n2, s2)
        for k, (pn, ps) in pre.items():
            d = res["arms"][f"{n}_{k}"]
            d["zero_shot"].append(pn.acc(i3, y3) if k != "scratch" else None); d["pre_steps"].append(ps)
            for f, frac in FR.items():
                rng = np.random.default_rng(seed * 10 + 3)
                tr, hb = split(add3, rng, 1 - frac)
                ti, ty = make_windows(tr, W); hi, hy = make_windows(hb, W)
                net = copy.deepcopy(pn)
                if hasattr(net, "_adam"): del net._adam
                s = net.train(ti, ty, CAP, LR)
                d[f"steps_{f}"].append(s if s is not None else 2 * CAP)
                d[f"heldback_{f}"].append(net.acc(hi, hy))
    print("seed", seed, {a: (res["arms"][a]["steps_f8"][-1], round(res["arms"][a]["heldback_f8"][-1], 2)) for a in arms}, flush=True)
for a, d in res["arms"].items():
    zs = [x for x in d["zero_shot"] if x is not None]
    print(f"{a:18s} zero-shot {np.mean(zs) if zs else float('nan'):.3f} | f8 steps {np.median(d['steps_f8']):.0f} heldback {np.mean(d['heldback_f8']):.3f} | f23 steps {np.median(d['steps_f23']):.0f} heldback {np.mean(d['heldback_f23']):.3f}")
print(reg9.report(ID, res, "zero_shot = share of all 512 three-term sums right after the two-term lesson and before any three-term sum is shown (None for scratch); commonest_answer_share is the share a network always giving the commonest answer would get. A run that never got every shown sentence right in 3000 steps counts as 6000 steps.", dry=args.dry))
json.dump(res, open(D + "/" + ("at003_dry_results.json" if args.dry else "at003_results.json"), "w"))
