"""sm004: longer sentences. Teach two-term sums (or all five two-term kinds), then show three-term sums a + b + c = d (digits 0 to 7, 512 sentences).
Zero-shot: accuracy on all 512 three-term sentences with none of them ever shown. Then two training-set sizes (a eighth: 64 sentences; two thirds: 341),
steps to get every training sentence right and accuracy on the rest, against learning from nothing and against a lesson with shuffled answers.
Run: taskset -c 4 .venv/bin/python growing_networks/work/stream/sm004.py [--dry] [--seeds ...]"""
import sys, json, argparse, copy
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sl8 import *
import reg8

ID = "sm004-longer-sentences"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(8400, 8410)))
args = ap.parse_args()
NETS = {"full": ("full", 0, 24), "win5": (None, 5, 32)}
LR, CAP = 0.03, 3000
FRACS = {"f8": 1 / 8, "f23": 2 / 3}
pred = {"all": [
    {"measure": "zero_shot", "arm": "full_after2", "is": "<=", "value": 0.2, "stat": "mean"},
    {"measure": "zero_shot", "arm": "win5_after2", "is": "<=", "value": 0.2, "stat": "mean"},
    {"measure": "steps_f8", "arm": "full_after2", "is": "<", "than_arm": "full_scratch", "times": 0.8},
    {"measure": "steps_f8", "arm": "win5_after2", "is": "<", "than_arm": "win5_scratch", "times": 0.8},
    {"measure": "heldback_f8", "arm": "full_after2", "is": ">", "than_arm": "full_scratch", "times": 1.2, "stat": "mean"},
]}
arms = {f"{n}_{k}": f"network {n} ({NETS[n]}), {k}" for n in NETS for k in ("scratch", "after2", "after5", "shuffled")}
reg8.register(ID, "After learning two-term sentences one symbol at a time, can the same network answer three-term sums it has never been shown, and does it learn them in fewer steps than from nothing?",
    "A network that reads one symbol at a time can be shown a longer sentence without any new input; but the answer to a + b + c needs the running sum of three numbers, which a network taught only a + b has no reason to have. So zero-shot accuracy should be near chance (the commonest answer is right for about 0.1 of the sentences). Having learned a + b should still help: a network that already orders and adds digits should need fewer steps (below 0.8 times) and answer more of the held-back three-term sums (at least 1.2 times) when shown only a eighth of them.",
    pred, arms, ["add3"], args.seeds,
    {"cap_steps": CAP, "lr": LR, "embedding_dim": 4, "loss": "last symbol only", "training fractions": "an eighth and two thirds of the 512 three-term sentences"},
    "taskset -c 4 .venv/bin/python growing_networks/work/stream/sm004.py", "growing_networks/work/stream/sm004.py", dry=args.dry, follows=["sm001-smallest-memory"])
add3, add2 = sentences("add3"), sentences("add")
two_all = all_rows(KINDS)
common = np.bincount(add3[:, -1])[add3[:, -1].min():].max() / len(add3)
res = {"arms": {a: {"zero_shot": [], "pre_steps": [], **{f"{m}_{f}": [] for f in FRACS for m in ("steps", "heldback", "compute")}} for a in arms}, "commonest_answer_share": float(common)}
for seed in args.seeds:
    for n, (rec, win, h) in NETS.items():
        base = Net(h, 4, np.random.default_rng(seed), ANSWERS, K=5, rec=rec, win=win)
        pre = {}
        pre["scratch"] = (base, None)
        n2 = copy.deepcopy(base); s2 = n2.train(add2, CAP, LR, last_only=True); pre["after2"] = (n2, s2)
        n5 = copy.deepcopy(base); s5 = n5.train(two_all, CAP, LR, last_only=True); pre["after5"] = (n5, s5)
        ns = copy.deepcopy(base); sh = add2.copy(); sh[:, -1] = sh[np.random.default_rng(seed + 5).permutation(len(sh)), -1]
        ns.train(sh, s2 if s2 else CAP, LR, last_only=True, stop=None); pre["shuffled"] = (ns, s2)
        for k, (pn, ps) in pre.items():
            d = res["arms"][f"{n}_{k}"]
            d["zero_shot"].append(pn.acc_last(add3) if k != "scratch" else None); d["pre_steps"].append(ps)
            for f, frac in FRACS.items():
                rng = np.random.default_rng(seed * 10 + 3)
                tr, hb = split(add3, rng, 1 - frac)
                net = copy.deepcopy(pn); net.compute = 0.0
                s = net.train(tr, CAP, LR, last_only=True)
                d[f"steps_{f}"].append(s if s is not None else CAP * 2)    # a run that never mastered counts as twice the cap
                d[f"heldback_{f}"].append(net.acc_last(hb)); d[f"compute_{f}"].append(net.compute)
    print("seed", seed, {a: (res["arms"][a]["steps_f8"][-1], round(res["arms"][a]["heldback_f8"][-1], 2)) for a in arms}, flush=True)
for a, d in res["arms"].items():
    zs = [x for x in d["zero_shot"] if x is not None]
    print(f"{a:16s} zero-shot {np.mean(zs) if zs else float('nan'):.3f}  f8 steps {np.median(d['steps_f8']):.0f} heldback {np.mean(d['heldback_f8']):.3f} | f23 steps {np.median(d['steps_f23']):.0f} heldback {np.mean(d['heldback_f23']):.3f}")
print(reg8.report(ID, res, "zero_shot is the accuracy on all 512 three-term sentences after the first lesson and before any three-term sentence (None for scratch). A run that never got every training sentence right in 3000 steps counts as 6000 steps. Digits 0 to 7, answers 0 to 21; the answer classes are the same for every arm, so untrained answers can still be given.", dry=args.dry))
json.dump(res, open(__file__.replace(".py", "_dry_results.json" if args.dry else "_results.json"), "w"))
