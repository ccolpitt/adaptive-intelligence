import sys, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/world")
from wlib import *
for rung in ("2","3"):
  for code,out in [("thermo","thermo"),("thermo","class"),("thermo","number"),("onehot","thermo"),("number","thermo")]:
    for seed in (100, 101, 102):
        held = split_states(seed)
        qs = QUESTIONS if rung=="3" else [q for q in QUESTIONS if q[2]==0]
        tr = [q for q in qs if (q[0], q[1]) not in held]; he = [q for q in qs if (q[0], q[1]) in held]
        t0 = time.time()
        net, r = grow_fit(encode(tr, code), targets(tr), seed, out=out)
        print(rung, code, out, seed, r, "held", round(accuracy(net, encode(he, code), targets(he)), 3), round(time.time() - t0, 1), flush=True)
