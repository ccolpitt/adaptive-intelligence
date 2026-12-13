"""st003: one network, two ways of showing a number. Teach from numbers then symbols (and the other order).
Run: taskset -c 2 .venv/bin/python growing_networks/work/streams/st003.py [--dry] [--seeds ...]"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sl import *
from reuse import *
import reg

ID = "st003-reuse-across-channels"
ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seeds", type=int, nargs="*", default=list(range(6000, 6010)))
args = ap.parse_args()
JOBS = [(t, [(t, n)]) for t, n in TASKS4] + [("all", TASKS4)]
ARMS = {"scratch_sym": "fresh network, symbols only, smallest size that masters",
        "scratch_num": "fresh network, numbers only, smallest size that masters",
        "num_then_sym": "one network: taught from numbers (smallest size), then from symbols with the fewest NEW neurons (all weights open)",
        "shuf_then_sym": "control: same size and same number of steps on SHUFFLED number answers, then symbols as in num_then_sym",
        "sym_then_num": "the other order: symbols first, then numbers",
        "shuf_then_num": "control for the other order"}
pred = {"all": [
    {"measure": "new_hidden:all", "arm": "num_then_sym", "is": "<", "than_arm": "scratch_sym", "times": 1.0},
    {"measure": "steps:all", "arm": "num_then_sym", "is": "<", "than_arm": "scratch_sym", "times": 1.0},
    # after a dry run on seeds 100, 101 (not the registered seeds) the shuffled-answer warm start looked as good as the real one in steps:
    {"measure": "steps:all", "arm": "num_then_sym", "is": ">=", "than_arm": "shuf_then_sym", "times": 0.8},
    {"measure": "new_hidden:all", "arm": "sym_then_num", "is": "<", "than_arm": "scratch_num", "times": 1.0},
    {"measure": "steps:all", "arm": "sym_then_num", "is": ">=", "than_arm": "shuf_then_num", "times": 0.8},
]}
reg.register(ID, "Taught on one network from numbers first, does the symbol version of the same tasks take fewer steps and fewer new neurons than from nothing, and more than after a shuffled-answer warm start? And the other order?",
    "If symbols' vectors can come to mean the numbers (st002), the neurons built for the number code can be reused: the symbol version needs fewer new neurons and fewer steps than from nothing. A shuffled-answer first phase gives only a general warm start, so it should help less.",
    pred, ARMS, [t for t, _ in TASKS4] + ["all four together"], args.seeds,
    {"max_steps": 4000, "lr": 0.02, "sizes": list(SIZES), "new_neurons_tried": list(KS)},
    "taskset -c 2 .venv/bin/python growing_networks/work/streams/st003.py", "growing_networks/work/streams/st003.py",
    "number code / one-hot symbols (see sl.py)", dry=args.dry)
res = {"arms": {a: {} for a in ARMS}}


def put(arm, job, seed_i, **kw):
    for k, v in kw.items():
        res["arms"][arm].setdefault(f"{k}:{job}", []).append(v)


for job, tasks in JOBS:
    for seed in args.seeds:
        Xn, yn, _, _ = data(tasks, "num")
        Xs, ys, _, _ = data(tasks, "sym")
        for arm, X, y in (("scratch_sym", Xs, ys), ("scratch_num", Xn, yn)):
            net, s, search = min_size(X, y, seed, sizes=SIZES)
            put(arm, job, seed, new_hidden=net.h if net else None, steps=s, compute=net.compute if net else None)
        for first, second, xa, ya, xb, yb in (("num", "sym", Xn, yn, Xs, ys), ("sym", "num", Xs, ys, Xn, yn)):
            real, s_a, _ = first_phase(xa, ya, seed, False)
            arm_real = f"{first}_then_{second}"
            arm_shuf = f"shuf_then_{second}"
            if real is None:
                for arm in (arm_real, arm_shuf):
                    put(arm, job, seed, new_hidden=None, steps=None, compute=None, total_hidden=None, first_steps=None)
                continue
            shuf_rng = np.random.default_rng(seed + 77)
            _, ysh, _, _ = data(tasks, first, rng_shuffle=shuf_rng)
            shuf, _, _ = first_phase(xa, ysh, seed, True, ref_size=real.h, ref_steps=s_a)
            for arm, base in ((arm_real, real), (arm_shuf, shuf)):
                n, k, s, c, search = warm(base, xb, yb)
                put(arm, job, seed, new_hidden=k, steps=s, compute=c, total_hidden=None if n is None else n.h, first_steps=s_a,
                    first_size=real.h)
    for arm in ARMS:
        r = res["arms"][arm]
        def med(key):
            v = [x for x in r.get(f"{key}:{job}", []) if x is not None]
            return f"{np.median(v):.1f}" if v else "-"
        fails = sum(x is None for x in r[f"new_hidden:{job}"])
        print(f"{job:6s}{arm:15s} new/hidden {med('new_hidden'):>5s} steps {med('steps'):>7s} compute {med('compute'):>10s} unmastered {fails}", flush=True)
out = reg.report(ID, res, "Seeds 6000-6009. new_hidden = hidden neurons added for the second way of showing (for scratch arms, the whole network). Shuffled arm: same size and number of steps as the real first phase, answers shuffled among questions; the first phase of the shuffled arm does not master (it is only a warm start). Memory counts all 22 input rows in every arm.", dry=args.dry)
print(out)
json.dump(res, open(__file__.replace(".py", "_results.json"), "w"))
