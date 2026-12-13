"""Speed of the matrix path against the round-four network (and against the node-by-node form of the new one).
  OMP_NUM_THREADS=1 PYTHONPATH=.:growing_networks/work/core_next taskset -c 12 .venv/bin/python growing_networks/work/core_next/bench_speed.py"""
import time, sys
import numpy as np
import network_v02 as old, network_v03 as new

def build(mod, n_hid, reads_hidden, seed=0, n_in=9, n_out=1):
    r = np.random.default_rng(seed); net = mod.Network(n_in, n_out, "tanh", "tanh")
    hs = [net.add_node() for _ in range(n_hid)]
    for h in hs:
        for i in net.input_ids: net.add_connection(i, h, float(r.normal(0, .3)))
    if reads_hidden:
        for k, h in enumerate(hs):
            for h2 in hs[max(0, k - reads_hidden):k]: net.add_connection(h2, h, float(r.normal(0, .1)))
    for h in hs:
        for o in net.output_ids: net.add_connection(h, o, float(r.normal(0, .3)))
    return net

def t(f, n):
    f(); s = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - s) / n * 1000

print("hidden  reads-hidden  batch | old run ms | new run ms | new node-by-node ms | run x | old slopes ms | new slopes ms | slopes x")
for n_hid, rh, batch in [(8, 0, 16), (32, 0, 64), (128, 0, 256), (128, 8, 256), (512, 0, 256), (200, 199, 256)]:
    a, b = build(old, n_hid, rh), build(new, n_hid, rh)
    x = np.random.default_rng(1).normal(size=(batch, 9)); y = np.random.default_rng(2).normal(size=(batch, 1))
    n = 20 if n_hid < 300 else 5
    ro, rn, rnn = t(lambda: a.run(x), n), t(lambda: b.run(x), n), t(lambda: b.run(x, fast=False), n)
    so, sn = t(lambda: a.error_and_slopes(x, y), n), t(lambda: b.error_and_slopes(x, y), n)
    assert np.allclose(a.run(x), b.run(x), atol=1e-10)
    print(f"{n_hid:6d} {rh:12d} {batch:6d} | {ro:10.3f} | {rn:10.3f} | {rnn:19.3f} | {ro/rn:5.1f} | {so:13.3f} | {sn:13.3f} | {so/sn:8.1f}")
