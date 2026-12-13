import sys, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/world")
from control import *
nx = TRUE_NX
dt = {t: distances(nx, TASKS[t]) for t in TASKS}
st = {t: starts_of(TASKS[t], dt[t]) for t in TASKS}
for t in TASKS: print(t, len(st[t]), "max opt steps", max(dt[t][s] for s in st[t]), "mean", np.mean([dt[t][s] for s in st[t]]))
for alpha, eps in [(1.0,0.1),(1.0,0.3),(0.5,0.2),(0.5,0.5),(0.3,0.3)]:
    for seed in (100,101,102):
        t0=time.time(); r = qlearn(TASKS["base"], st["base"], dt["base"], seed, alpha, eps); print("Q", alpha, eps, seed, r, round(time.time()-t0,1), flush=True)
for seed in (100,101,102):
    t0=time.time()
    o, log = plan_learner(["base","new1","new2","new3"], st, dt, seed, [50,100,150,200,300,400,600,800,1200])
    print("plan", seed, o, [ (l["W"], l["fit"], l["hidden"], l["base"]) for l in log], round(time.time()-t0,1), flush=True)
