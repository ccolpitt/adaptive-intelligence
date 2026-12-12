"""Check: fastnet gradient equals the core gradient, and to_core scores the same."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import *  # noqa
import ladder_v1 as L
from t005_ladder_difficulty import Rep
import fastnet

task = L.CALC_ALL
rep = Rep(task, "one_hot")
x, y = rep.inputs(task), rep.targets(task)
net = fastnet.Net(rep.width, [5, 4], task.n_outputs, np.random.default_rng(3), 0.5)
loss, gW, gb = net.loss_grads(x, y)
core = net.to_core()
err, g_w, g_b = core.error_and_slopes(x, y)
print("loss", loss, "core", err, "diff", abs(loss - err))
# compare every gradient entry
ids = {}
pos = 0
blocks = []
for s in net.sizes:
    blocks.append(list(range(pos, pos + s))); pos += s
mx = 0
for (i, j), g in gW.items():
    for r, a in enumerate(blocks[i]):
        for k, bb in enumerate(blocks[j]):
            mx = max(mx, abs(g[r, k] - g_w[a, bb]))
for j in range(1, net.nb):
    for k, bb in enumerate(blocks[j]):
        mx = max(mx, abs(gb[j][k] - g_b[bb]))
print("max gradient diff", mx)
out_f = net.forward(x)[-1]
out_c = core.run(x)
print("output diff", np.abs(out_f - out_c).max())
print("core score", evaluator.score(core, task, rep)["score"], "fast share", net.predict_sign_ok(x, y).mean())
