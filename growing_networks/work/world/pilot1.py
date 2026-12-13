import sys, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/world")
from wlib import *
rung = sys.argv[1]
for code in ("thermo", "onehot", "number"):
    for seed in (100, 101, 102):
        held = split_states(seed)
        if rung == "3": qs = QUESTIONS
        elif rung == "2": qs = [q for q in QUESTIONS if q[2] == 0]
        else: qs = [q for q in QUESTIONS if q[2] == 0 and no_bounce(q[0], q[1])]
        tr = [q for q in qs if (q[0], q[1]) not in held]; he = [q for q in qs if (q[0], q[1]) in held]
        t0 = time.time()
        net, r = grow_fit(encode(tr, code), targets(tr), seed)
        print(rung, code, seed, r, "held", round(accuracy(net, encode(he, code), targets(he)), 3), baselines(tr, he, code), round(time.time() - t0, 1), flush=True)
