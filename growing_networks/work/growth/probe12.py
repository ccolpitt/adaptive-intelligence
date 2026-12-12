import numpy as np
import share
from share import *
orig = share.candidate
for steps, lr in ((80, 0.5), (400, 0.5), (400, 2.0), (1500, 2.0)):
    def cand(net, x, y, rng, feed_ids, restarts=24, steps_=steps, lr_=lr, **kw):
        return orig(net, x, y, rng, feed_ids, restarts=restarts, steps=steps_, lr=lr_)
    share.candidate = cand
    row = []
    for num in (75, 22, 97, 137, 100, 214, 90):
        f = tasks.boolean_function(3, num); r = []
        for s in range(3):
            rng = np.random.default_rng(s); net = fresh(3, 1, rng)
            st = train(net, {0: f}, rng, max_steps=1500)
            r.append(net.n_hidden if st is not None else -1)
        row.append((num, r))
    print(steps, lr, row, flush=True)
