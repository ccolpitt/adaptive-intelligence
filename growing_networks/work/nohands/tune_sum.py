import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nh_exp
from nh_exp import *
sd = int(sys.argv[1]); hp = json.loads(sys.argv[2])
t, (xh, yh) = sums_task(sd)
L = Learner([t], 16, 0, 15, sd, dict(prune=False, remove_idle=False, max_steps=4000, n0=1, grow=1, **hp), use_gate=False); r = L.run()
with torch.no_grad(): ah = ((L.net(xh) > 0) == (yh > 0)).all(1).float().mean().item()
print("train", r["final"]["sums"], "heldback", ah, "H", L.net.H, f"{r['seconds']:.1f}s", flush=True)
