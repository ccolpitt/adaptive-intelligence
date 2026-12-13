"""st004: one meaning, two channels. After a network has learned the four tasks from numbers and from symbols, do the number v
and the symbol v set the same hidden neurons going?
Run: taskset -c 2 .venv/bin/python growing_networks/work/streams/st004.py [--dry] [--seeds ...]"""
import sys, json, argparse, copy
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sl import *
from reuse import *
import reg

ID = "st004-one-meaning-two-channels"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(6000, 6010)))
args = ap.parse_args()
ARMS = {"real": "numbers first (smallest network), then symbols with the fewest new neurons, then both mixed until every question of both is right",
        "shuffled": "control: first phase on shuffled answers (same size and steps), then the same two phases",
        "symbols_first": "the other order, real answers",
        "mixed_scratch": "control: both channels mixed from nothing, smallest network that masters"}
pred = {"all": [
    {"measure": "gap", "arm": "real", "is": ">=", "value": 0.5},
    {"measure": "top1", "arm": "real", "is": ">=", "value": 0.7},
    {"measure": "gap", "arm": "shuffled", "is": "<", "than_arm": "real", "times": 0.6},
    {"measure": "top1", "arm": "mixed_scratch", "is": "<", "than_arm": "real", "times": 1.0},
]}
reg.register(ID, "After the same tasks are learned from numbers and from symbols on one network, does the number 3 set the same hidden neurons going as the symbol 3, more than it matches other digits?",
    "If the symbols' vectors come to carry the meaning of the numbers, the hidden neurons built for the number code are reused, so the pattern of hidden activity for number v looks like that for symbol v. A shuffled-answer first phase leaves no such link; a network that learns both mixed from nothing has no reason for either.",
    pred, ARMS, [t for t, _ in TASKS4], args.seeds,
    {"max_steps": 4000, "mixed_phase_tries": 4, "lr": 0.02},
    "taskset -c 2 .venv/bin/python growing_networks/work/streams/st004.py", "growing_networks/work/streams/st004.py",
    "number code / one-hot symbols (see sl.py)", dry=args.dry)


def mixed_phase(net, Xn, yn, Xs, ys):
    X, y = np.vstack([Xn, Xs]), np.concatenate([yn, ys])
    added = 0
    for _ in range(4):
        s = net.train(X, y, max_steps=3000, lr=0.02)
        if s is not None:
            return added, True
        net.grow(2)
        added += 2
    return added, False


res = {"arms": {a: {} for a in ARMS}}
def put(arm, **kw):
    for k, v in kw.items():
        res["arms"][arm].setdefault(k, []).append(v)

tasks = TASKS4
Xn, yn, _, _ = data(tasks, "num")
Xs, ys, _, _ = data(tasks, "sym")
for seed in args.seeds:
    for arm, first in (("real", "num"), ("shuffled", "num"), ("symbols_first", "sym")):
        xa, ya, xb, yb = (Xn, yn, Xs, ys) if first == "num" else (Xs, ys, Xn, yn)
        real, s_a, _ = first_phase(xa, ya, seed, False)
        base, comp_a = real, real.compute
        if arm == "shuffled":
            _, ysh, _, _ = data(tasks, "num", rng_shuffle=np.random.default_rng(seed + 77))
            base, _, comp_a = first_phase(xa, ysh, seed, True, ref_size=real.h, ref_steps=s_a)
        n, k, s_b, comp_b, _ = warm(base, xb, yb)
        acc_first_after = n.accuracy(xa, ya, count=False) if n is not None else None
        added, ok = mixed_phase(n, Xn, yn, Xs, ys)
        o = overlap(n, tasks)
        put(arm, gap=o["same"] - o["other"], same=o["same"], other=o["other"], top1=o["top1"], fire=o["fire"],
            hidden=n.h, first_size=real.h, new_in_second=k, first_acc_after_second=acc_first_after,
            added_in_mixed=added, mixed_ok=int(ok), compute_total=n.compute + comp_a, steps_second=s_b)
    net, s, search = min_size(np.vstack([Xn, Xs]), np.concatenate([yn, ys]), seed, sizes=SIZES)
    o = overlap(net, tasks)
    put("mixed_scratch", gap=o["same"] - o["other"], same=o["same"], other=o["other"], top1=o["top1"], fire=o["fire"], hidden=net.h,
        compute_total=net.compute, steps=s)
    print("seed", seed, {a: round(res["arms"][a]["gap"][-1], 2) for a in ARMS}, {a: res["arms"][a]["top1"][-1] for a in ARMS}, flush=True)
for a in ARMS:
    r = res["arms"][a]
    print(f"{a:14s}" + "  ".join(f"{k} {np.mean([x for x in v if x is not None]):.2f}" for k, v in r.items()))
out = reg.report(ID, res, "Seeds 6000-6009; four tasks together (add 0..3; less, equal, succ 0..7). Patterns: mean hidden activity over the questions containing digit v, centred by subtracting the mean over digits of that channel; same = cosine of number-v and symbol-v patterns, other = mean cosine of number-v with symbol-w, w != v; top1 = share of digits whose most similar symbol pattern is the same digit (chance 1/8). compute_total includes the first phase and the mixed phase.", dry=args.dry)
print(out)
json.dump(res, open(__file__.replace(".py", "_results.json"), "w"))
