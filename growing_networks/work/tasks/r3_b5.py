import sys, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/tasks")
from r3_climb import *
rep, seed = sys.argv[1], int(sys.argv[2])
t = time.time()
net, rows = climb(rep, seed, rungs=RUNGS + ["B5"], mode="freeze", max_steps={"B5": 60000} | {r: (40000 if len(raw_questions(r)) > 100 else 6000) for r in RUNGS})
for r in rows[-3:]:
    print(r["rung"], r["mastered"], r["steps"], r["new_nodes"], r["hidden"], r["conn"], "%.2e" % r["work"], r["all_kept"], flush=True)
print("time", time.time() - t)
