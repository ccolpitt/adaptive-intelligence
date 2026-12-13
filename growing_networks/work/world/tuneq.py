import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/world")
from control import *
dt = {t: distances(TRUE_NX, TASKS[t]) for t in TASKS}; st = {t: starts_of(TASKS[t], dt[t]) for t in TASKS}
for t in ("base", "new3"):
  for alpha in (1.0, 0.7, 0.5):
    for eps in (0.02, 0.05, 0.1, 0.2):
        r = [qlearn(TASKS[t], st[t], dt[t], s, alpha, eps, check=20) for s in range(100, 106)]
        print(t, alpha, eps, "solved", np.median([x["tries_solved"] for x in r]), "optimal", np.median([x["tries_optimal"] or 1e9 for x in r]), flush=True)
