import sys
from gr import *
import gr
fam_, n = sys.argv[1], int(sys.argv[2]); stage = int(sys.argv[3]); seed = 100
tasks = dh.fam(fam_, n)
hp = dict(GHP, **dict(reads="ans", gstart=2.0, glr=0.15, lam=0.0, screen=1, trial=25))
# learn first `stage` tasks with the plain no-prune rule to get a state
st = State(); res = learn_gated(tasks[:stage], seed, dict(reads="ans", gstart=0.5, glr=0.3, lam=0.002, screen=1, trial=25))
# rebuild state is not returned; re-run manually
st = State()
for i, t in enumerate(tasks[:stage + 1]):
    sd = seed * 1000 + i
    if i < stage:
        a = Gated(st, t, False if i == 0 else "ans", 16, sd, hp); a.run(4000); a.commit()
    else:
        qs = 32; tsub = dict(t, x=t["x"][:qs], y=t["y"][:qs], acols=active(t))
        a = Gated(st, tsub, "ans", 16, sd, hp); a.train(25)
        base = bce(a.out(), a.y).item(); print("task", t["name"], "nr", a.nr, "loss after warm-up", round(base, 4), "gates", (a.gs > 0).sum().item())
        with torch.no_grad():
            for j in range(a.nr):
                a.locked = torch.zeros(a.nr, dtype=torch.bool); a.locked[j] = True
                print(" close", j, "delta", round(bce(a.out(), a.y).item() - base, 4))
