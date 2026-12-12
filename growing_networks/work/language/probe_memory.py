"""Settings probe for the memory task, on seeds 300 to 307 (not the seeds of the records)."""
import numpy as np
from growing_networks.work.language import extnet as X
xs, ys, mask = X.same_as_last()
for hidden, scale, rate in [(3, 0.5, 0.02), (3, 1.5, 0.02), (3, 1.5, 0.05), (6, 1.0, 0.02), (6, 1.5, 0.05), (2, 1.5, 0.05)]:
    ok, sa = 0, []
    for seed in range(300, 308):
        net = X.memory_network(np.random.default_rng(seed), True, hidden=hidden, scale=scale)
        X.adam_train(net, xs, ys, mask, 1500, rate=rate)
        a = net.accuracy(xs, ys, mask)
        ok += a == 1.0
        sa.append(round(net.step_accuracy(xs, ys, mask), 2))
    print(hidden, scale, rate, ok, sa, flush=True)
