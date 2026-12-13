import sys, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/world")
from wlib import *
for out in ("number","thermo","class"):
  for wd, win in [(0.01,100),(0.003,100),(0.001,100),(0.003,50)]:
    for seed in (100, 101):
        held = split_states(seed); qs = QUESTIONS
        tr = [q for q in qs if (q[0], q[1]) not in held]; he = [q for q in qs if (q[0], q[1]) in held]
        t0 = time.time()
        net, r = grow_fit(encode(tr, "thermo"), targets(tr), seed, out=out, wd=wd, window=win, cap=20000)
        print(out, wd, win, seed, r, "held", round(accuracy(net, encode(he, "thermo"), targets(he)), 3), round(time.time() - t0, 1), flush=True)
