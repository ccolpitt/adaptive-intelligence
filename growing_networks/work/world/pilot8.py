import sys, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/world")
from wlib import *
for win in (100, 300):
  for frac in (1.0, 2/3):
    for seed in (100, 101, 102):
        held = split_states(seed, frac) if frac < 1 else set()
        tr, he = split_questions(QUESTIONS, held)
        t0 = time.time()
        net, r = grow_fit(encode(tr, "thermo"), targets(tr), seed, out="number2", window=win, cap=20000)
        print(win, round(frac,2), seed, r, "held", round(accuracy(net, encode(he, "thermo"), targets(he)),3) if he else None, round(time.time()-t0,1), flush=True)
