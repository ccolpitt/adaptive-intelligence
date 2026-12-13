import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/world")
from control import *
import control
task = TASKS["new1"]
dt = distances(TRUE_NX, task); st = starts_of(task, dt)
rng = np.random.default_rng(6)
n = len(STATES); Q = np.zeros((n, 3)); goal = {SIDX[g] for g in task["goal"]}
tries = 0
s = st[rng.integers(len(st))]
for t in range(20):
    a = int(rng.integers(3)) if rng.random() < 0.1 else int(np.argmax(Q[s] + rng.random(3) * 1e-9))
    s2 = TRUE_NX[s, a]; tries += 1
    if s2 in goal: Q[s, a] += 1.0 * (-1 - Q[s, a]); print("goal at", t); break
    Q[s, a] += 1.0 * (-1 + Q[s2].max() - Q[s, a]); s = s2
pol = Q.argmax(1)
print(evaluate(pol, st, task, dt))
res = [run_policy(pol, s0, task) for s0 in st]
print(sum(r is None for r in res), "failed;", "n starts", len(st))
print(np.count_nonzero(Q))
