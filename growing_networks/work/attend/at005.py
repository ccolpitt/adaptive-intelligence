"""at005: could a growth rule have chosen the attention step? Start from one window neuron. Whenever training stalls (last-symbol training loss fell under 3% over 50 steps,
and at least 100 steps since the last addition; or 400 steps), add one of two things: A = one more window neuron (reads the current symbol, every window slot and every head);
B = one more attention head (dk=2, read by every neuron) together with one new neuron that reads the current symbol and the heads but not the window slots.
Rule 'rule': try each for 20 steps on a copy, score = fall of the loss on a slice of training sentences set aside (never trained on) per multiply-add the candidate adds to the cost of a question,
take the larger. Controls: 'random' (A or B by a coin, no trial), 'neurons_only' (always A), 'heads_only' (always B). Everything the rule spends (trials, slice tests) is in the bill.
Weight decay 0.01 everywhere. A third of each kind is held back for the final test; of the remaining, a quarter of each kind is the slice.
Run: taskset -c 3 .venv/bin/python growing_networks/work/attend/at005.py [--dry] [--seeds ...]"""
import sys, json, argparse, copy
sys.dont_write_bytecode = True
import numpy as np
D = __file__.rsplit("/", 1)[0]
sys.path.insert(0, D)
from att import *
from grow import stalled
import reg9

ID = "at005-growth-rule-picks-attention"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(9900, 9910)))
args = ap.parse_args()
LR, WD, W, CAP_STEPS, TRIAL = 0.03, 0.01, 4, 6000, 20
MODES = ["rule", "random", "neurons_only", "heads_only"]
pred = {"all": [
    {"measure": "mastered", "arm": "rule", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "share_head_steps", "arm": "rule", "is": ">=", "value": 0.5, "stat": "mean"},
    {"measure": "mastered", "arm": "neurons_only", "is": "<=", "value": 0.5, "stat": "mean"},
    {"measure": "compute", "arm": "rule", "is": "<", "than_arm": "neurons_only", "times": 1.0},
]}
reg9.register(ID, "Offered window neurons and an attention step as the two things it may add, scored on a slice of training sentences set aside, does a growth rule pick the attention step, and does it reach every training sentence right with less work than the controls?",
    "A plain window neuron can only read symbols at fixed slots; with kinds of sentence that put the numbers at different places (a + b, max a b, next a) the neurons needed are many. A head finds the numbers by content and distance, so the loss on the set-aside slice should fall more per multiply-add after adding a head, and the rule should choose heads at least half the time. Growth with window neurons only is predicted not to reach every training sentence within the cap on at least half of the seeds and to cost more than the rule when it does.",
    pred, {"rule": "try both for 20 steps, take the larger loss fall on the set-aside slice per multiply-add", "random": "coin between the two, no trials",
           "neurons_only": "always a window neuron", "heads_only": "always a head with a new neuron"},
    ["less", "add", "sub", "next", "max"], args.seeds,
    {"cap_steps": CAP_STEPS, "lr": LR, "weight_decay": WD, "trial_steps": TRIAL, "window": W, "embedding_dim": 4, "dk": 2, "max_heads": 4, "max_neurons": 40},
    "taskset -c 3 .venv/bin/python growing_networks/work/attend/at005.py", "growing_networks/work/attend/at005.py", dry=args.dry,
    follows=["at002-heldback-attention"])


def run(seed, mode):
    rng = np.random.default_rng(seed)
    tr_all, hb, ktr, khb = split_by_kind(KINDS, rng)
    fit, sl = [], []
    for k in KINDS:
        sub = tr_all[ktr == k]
        f, s = split(sub, rng, 0.25)
        fit.append(f); sl.append(s)
    fit, sl = stack(*fit), stack(*sl)
    ids, y = make_windows(fit, W); sids, sy = make_windows(sl, W); hids, hy = make_windows(hb, W)
    net = Net(1, 4, np.random.default_rng(seed), ANSWERS, W, heads=0, dk=2, lag="lin", win=True)
    crng = np.random.default_rng(seed + 77)
    used, since, losses, picks = 0, 0, [], []
    trial_compute = 0.0
    done = False

    def make(base, kind):
        c = copy.deepcopy(base)
        if kind == "A":
            c.add_neuron(win=True)
        else:
            if c.H >= 4: return None
            c.add_head(); c.add_neuron(win=False)
        return c

    while used < CAP_STEPS:
        s = net.train(ids, y, 25, LR, WD, check=5)
        if s is not None:
            used += s; done = True; break
        used += 25; since += 25
        net.compute += len(y) * net.question_cost()
        losses.append(net.loss(ids, y))
        if (since >= 100 and stalled(losses)) or since >= 400:
            if net.h >= 40: break
            c0 = net.question_cost()
            if mode == "rule":
                before = net.loss(sids, sy); best = None
                for kind in ("A", "B"):
                    c = make(net, kind)
                    if c is None: continue
                    cc0 = c.compute
                    if hasattr(c, "_adam"): del c._adam
                    c.train(ids, y, TRIAL, LR, WD, stop=False)
                    after = c.loss(sids, sy)
                    spent = (c.compute - cc0) + 2 * len(sy) * c.question_cost()
                    net.compute += spent; trial_compute += spent
                    gain = (before - after) / max(c.question_cost() - c0, 1.0)
                    if best is None or gain > best[0]: best = (gain, kind)
                kind = best[1]
            elif mode == "random": kind = "A" if crng.random() < 0.5 else "B"
            elif mode == "neurons_only": kind = "A"
            else: kind = "B"
            c = make(net, kind)
            if c is None:
                kind = "A"; c = make(net, "A")
            comp = net.compute
            net = c; net.compute = comp
            picks.append(kind)
            since = 0; losses = []
    ok = net.predict(hids) == hy
    out = dict(mastered=int(done), compute=net.compute if done else None, steps=used if done else None, hidden=net.h, heads=net.H,
               window_neurons=int(net.Mw.sum()), share_head_steps=(picks.count("B") / len(picks)) if picks else 0.0, additions=len(picks),
               trial_share=trial_compute / net.compute if net.compute else 0.0, stored=net.stored(), hb_all=float(ok.mean()))
    for k in KINDS: out[f"hb_{k}"] = float(ok[khb == k].mean())
    return out, picks


res = {"arms": {m: {} for m in MODES}, "picks": {m: [] for m in MODES}}
for seed in args.seeds:
    for m in MODES:
        out, picks = run(seed, m)
        for k, v in out.items(): res["arms"][m].setdefault(k, []).append(v)
        res["picks"][m].append("".join(picks))
    print("seed", seed, {m: (res["arms"][m]["mastered"][-1], res["arms"][m]["hidden"][-1], res["arms"][m]["heads"][-1], round(res["arms"][m]["hb_add"][-1], 2)) for m in MODES}, flush=True)
for m in MODES:
    d = res["arms"][m]
    cs = [c for c in d["compute"] if c is not None]
    print(f"{m:13s} mastered {np.mean(d['mastered']):.1f} median compute {np.median(cs) if cs else None} hidden {np.mean(d['hidden']):.1f} heads {np.mean(d['heads']):.1f} share heads {np.mean(d['share_head_steps']):.2f} hb_add {np.mean(d['hb_add']):.2f} hb_all {np.mean(d['hb_all']):.2f}")
print(reg9.report(ID, res, "share_head_steps = share of additions that were a head (B). compute = multiply-adds up to the first fit of the fitting sentences, including every trial and slice test the rule ran (trial_share says what share of the bill that was); None if never fitted within 6000 steps. picks = the string of additions, A window neuron, B head with neuron.", dry=args.dry))
json.dump(res, open(D + "/" + ("at005_dry_results.json" if args.dry else "at005_results.json"), "w"))
