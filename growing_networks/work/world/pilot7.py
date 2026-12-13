import sys, time
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/world")
from wlib import *
x = encode(QUESTIONS, "thermo"); T = targets(QUESTIONS)
for out in ("number", "thermo"):
  for h in (12, 20):
    for wd in (0.003, 0.0003):
      for lr in (0.03, 0.01):
        net = Net(x.shape[1], h, out, False, 100); ys = target_tensors(T, out)
        opt = torch.optim.Adam(net.parameters(), lr=lr); t0=time.time()
        best = 0
        for s in range(1, 12001):
            opt.zero_grad(); l = loss_fn(net, x, ys, wd); l.backward(); opt.step()
            if s % 1000 == 0:
                a = accuracy(net, x, T); best = max(best, a)
                if a == 1.0: break
        print(out, h, wd, lr, "steps", s, "acc", round(a,3), "loss", round(float(l),5), round(time.time()-t0,1), flush=True)
