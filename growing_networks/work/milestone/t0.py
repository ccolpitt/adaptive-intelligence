import time, sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/milestone")
from ms import *
for nm in NAMES:
    t = tasks_own()[nm]; print(nm, t["x"].shape, t["y"].shape)
print(tasks_common()["B1"]["y"].shape)
for nm, N in [("B1", 8), ("B3", 32), ("B4", 32), ("B4", 48)]:
    t0 = time.time(); r = alone(nm, N, 100); print(nm, N, r, round(time.time() - t0, 1), flush=True)
