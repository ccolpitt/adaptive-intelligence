import sys, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/tasks")
from r3_climb import *
rep, seed = sys.argv[1], int(sys.argv[2])
ms = {r: (15000 if len(raw_questions(r)) > 100 else 3000) for r in RUNGS}
t = time.time()
net, rows = climb(rep, seed, mode="plain", max_steps=ms, verbose=True)
print("time", time.time() - t)
