"""Compare the shared network's own compute count (net.work, network 0.3) with work2.py (the interpreter's count) on ungated networks.
    OMP_NUM_THREADS=1 PYTHONPATH=. taskset -c 12 .venv/bin/python growing_networks/work/core_next/check_work_counts.py"""
import numpy as np

from growing_networks.core.network import Network
from growing_networks.work.language import work2

for seed in range(4):
    r = np.random.default_rng(seed)
    net = Network(3, 2, "tanh", "tanh")
    hs = [net.add_node(bias=float(r.normal(0, .3))) for _ in range(5)]
    for h in hs:
        for i in net.input_ids:
            net.add_connection(i, h, float(r.normal()))
    for k, h in enumerate(hs):
        for h2 in hs[k + 1:]:
            if r.random() < .4:
                net.add_connection(h, h2, float(r.normal()))
    for h in hs:
        for o in net.output_ids:
            net.add_connection(h, o, float(r.normal()))
    x = r.normal(size=(7, 3))
    x[:2, 0] = 0.0                                   # some exact zeros, which cost nothing
    y = r.normal(size=(7, 2))
    net.track_work = True
    net.error_and_slopes(x, y)
    mine = (net.work["forward_mult"], net.work["forward_add"], net.work["backward_mult"], net.work["backward_add"])
    fm, fa = work2.forward_cost(net, net._act)
    bm, ba = work2.backward_cost(net, net._act, y)
    print(seed, "mine (fwd mult, fwd add, bwd mult, bwd add)", mine, "work2", (fm, fa, bm, ba))
