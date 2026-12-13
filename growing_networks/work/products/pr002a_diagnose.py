"""pr002a: diagnosis (descriptive, not a registered test). Grow with adding neurons only. At each stall, from a copy try one
adding and one product neuron, train each 1000 steps and record the fall in loss at 25, 50, 150, 300, 600, 1000 steps, and the
added connections. Shows whether a short trial favours adding neurons. Tasks B1, calc, P8V2; seeds 500-502; <= 5 stalls each."""
import json
import numpy as np
from common import *
import pr002_growth as g
res = {}
for name in ["B1", "calc", "P8V2"]:
    t = load(name); x, y = t["x"], t["y"]; tgt = (y > 0).float(); Q = len(x)
    for seed in (500, 501, 502):
        net = Net(t["D"], t["nout"], seed=seed); opt = torch.optim.Adam(net.parameters(), lr=0.03)
        losses = []; steps = 0; last = 0; ev = 0; work = [0]
        while steps < 6000 and ev < 5:
            done, used = g.train_steps(net, opt, x, y, tgt, 25, work, Q); steps += used
            if done: break
            with torch.no_grad(): losses.append(float(g.bce(net, x, tgt)))
            if steps - last >= 200 and len(losses) > 8 and losses[-1] > 0.99 * losses[-9]:
                l0 = losses[-1]; c0 = net.connections(); row = {"l0": l0, "H": net.H}
                for kind in ("add", "prod"):
                    cand = grown(net, kind, seed=seed * 1000 + ev); o2 = torch.optim.Adam(cand.parameters(), lr=0.03)
                    traj = {}
                    for s in range(1, 1001):
                        o2.zero_grad(); l = g.bce(cand, x, tgt); l.backward(); o2.step()
                        if s in (25, 50, 150, 300, 600, 1000):
                            with torch.no_grad(): traj[s] = round(l0 - float(g.bce(cand, x, tgt)), 4)
                    row[kind] = dict(fall=traj, added_conns=cand.connections() - c0)
                res[f"{name}|{seed}|{ev}"] = row; print(name, seed, ev, row, flush=True)
                net = grown(net, "add", seed=seed * 1000 + ev); opt = torch.optim.Adam(net.parameters(), lr=0.03)
                last = steps; losses = []; ev += 1
json.dump(res, open(os.path.join(HERE, "pr002a_results.json"), "w"), indent=1)
