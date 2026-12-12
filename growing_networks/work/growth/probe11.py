import numpy as np
import share
from share import *
for num in (75, 22, 97, 90):
    f = tasks.boolean_function(3, num); x = REP.inputs(f)
    rng = np.random.default_rng(0); net = fresh(3, 1, rng)
    log = []
    for chunk in range(5):
        st = train(net, {0: f}, rng, max_steps=300, max_hidden=1, grow=True)
        y = masked_y(net, x, {0: f}); e, g = grad_norm(net, x, y)
        log.append((net.n_hidden, round(e, 3), round(g, 5), round(score_col(net, f, 0), 3)))
        if st is not None:
            break
    print(num, [int(c) for c in format(num, '08b')][::-1], log, flush=True)
