"""Brackets: teach the inner expression first, the outer one second.

Layout (blocks, in order):
  0 inputs (17: a, op1, b, op2, c, shape, each one node per value)
  1 hL  hidden nodes reading (a, op1, b) only        2 hR  hidden nodes reading (b, op2, c) only
  3 uL  7 nodes, 'the value of a op1 b is k'        4 wR  7 nodes, 'the value of b op2 c is k'
  5 hC  hidden nodes of the combining part (read inputs, uL, wR)
  6 out 12 answer nodes.
Stage 1 teaches the 27-question inner task (a op b, 7 answer nodes) on a small
network; its strengths are copied into 1+3 (left) and 2+4 (right).
Stage 2 trains the rest on all 486 bracket questions; the inner parts are
frozen ('frozen'), trainable ('tuned'), or not taught at all ('structure_only':
the same wiring, random start, everything trainable).
"""
from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from common import *  # noqa: E402,F401,F403
import fastnet  # noqa: E402
import ladder_v1 as L  # noqa: E402
from t005_ladder_difficulty import Rep  # noqa: E402

OPS = {0: lambda x, y: x + y, 1: lambda x, y: x - y, 2: lambda x, y: x * y}


def inner_data():
    X, Y = [], []
    for a, o, b in product(range(3), range(3), range(3)):
        v = OPS[o](a, b)
        X.append([1.0 * (a == i) for i in range(3)] + [1.0 * (o == i) for i in range(3)] + [1.0 * (b == i) for i in range(3)])
        Y.append([1.0 if v == k else -1.0 for k in range(-2, 5)])
    return np.array(X), np.array(Y)


def bracket_data():
    task = L.BRACKETS
    rep = Rep(task, "one_hot")
    return task, rep, rep.inputs(task), rep.targets(task)


def teach_inner(h_in, seed, rate=0.05, steps=6000):
    X, Y = inner_data()
    net = fastnet.Net(9, [h_in], 7, np.random.default_rng(seed), 0.5, acts=["in", "tanh", "identity"])
    st, _ = fastnet.train(net, X, Y, rate, steps, opt="adam", check_every=25)
    return net, st


def build(h_in, h_c, seed, inner=None, freeze=False, scale=0.5):
    sizes = [h_in, h_in, 7, 7, h_c]
    z = lambda r, c: np.zeros((r, c))
    o = lambda r, c: np.ones((r, c))
    m01 = z(17, h_in); m01[0:9] = 1
    m02 = z(17, h_in); m02[6:15] = 1
    masks = {
        (0, 1): m01, (0, 2): m02, (0, 3): z(17, 7), (0, 4): z(17, 7), (0, 5): o(17, h_c), (0, 6): o(17, 12),
        (1, 2): z(h_in, h_in), (1, 3): o(h_in, 7), (1, 4): z(h_in, 7), (1, 5): z(h_in, h_c), (1, 6): z(h_in, 12),
        (2, 3): z(h_in, 7), (2, 4): o(h_in, 7), (2, 5): z(h_in, h_c), (2, 6): z(h_in, 12),
        (3, 4): z(7, 7), (3, 5): o(7, h_c), (3, 6): o(7, 12),
        (4, 5): o(7, h_c), (4, 6): o(7, 12),
        (5, 6): o(h_c, 12),
    }
    net = fastnet.Net(17, sizes, 12, np.random.default_rng(seed), scale, masks=masks,
                      acts=["in", "tanh", "tanh", "identity", "identity", "tanh", "identity"],
                      frozen=(1, 2, 3, 4) if freeze else ())
    if inner is not None:
        net.W[(0, 1)][0:9] = inner.W[(0, 1)]; net.b[1] = inner.b[1].copy()
        net.W[(0, 2)][6:15] = inner.W[(0, 1)]; net.b[2] = inner.b[1].copy()
        net.W[(1, 3)] = inner.W[(1, 2)].copy(); net.b[3] = inner.b[2].copy()
        net.W[(2, 4)] = inner.W[(1, 2)].copy(); net.b[4] = inner.b[2].copy()
    return net


def run_mode(mode, h_in, h_c, seed, rate=0.01, steps=15000, h_inner_steps=6000):
    """mode: frozen | tuned | structure_only. Returns dict."""
    task, rep, x, y = bracket_data()
    inner, st1 = (None, 0)
    if mode != "structure_only":
        inner, st1 = teach_inner(h_in, seed, steps=h_inner_steps)
        if st1 is None:
            return {"inner_steps": None, "steps": None, "share": None, "n_hidden": None}
    net = build(h_in, h_c, seed + 5000, inner=inner, freeze=(mode == "frozen"))
    st, _ = fastnet.train(net, x, y, rate, steps, opt="adam", check_every=25)
    return {"inner_steps": st1, "steps": st, "share": float(net.ok(x, y).mean()),
            "n_hidden": 2 * h_in + 14 + h_c, "connections": net.n_connections(), "net": net}


def fold_to_core(net):
    """The 7 'value' nodes are linear read-outs, so they fold into the strengths that
    leave them. Returns a core Network (tanh hidden nodes hL, hR, hC; identity outputs)
    that computes exactly the same function, so the unchanged core evaluator can score it."""
    W, b = net.W, net.b
    h_in, h_c = net.sizes[1], net.sizes[5]
    c = Network(17, 12, hidden_squash="tanh", output_squash="identity")
    hl = [c.add_node() for _ in range(h_in)]
    hr = [c.add_node() for _ in range(h_in)]
    hc = [c.add_node() for _ in range(h_c)]
    ins, outs = c.input_ids, c.output_ids

    def link(src, dst, M):
        for r, s_ in enumerate(src):
            for k, d_ in enumerate(dst):
                if abs(M[r, k]) > 0 or True:
                    c.add_connection(s_, d_, float(M[r, k]))
    for ids, key in ((hl, 1), (hr, 2)):
        for k, d_ in enumerate(ids):
            c.change_bias(d_, float(b[key][k]))
    link(ins[0:9], hl, W[(0, 1)][0:9]); link(ins[6:15], hr, W[(0, 2)][6:15])
    W13, W24 = W[(1, 3)], W[(2, 4)]
    link(ins, hc, W[(0, 5)])
    link(hl, hc, W13 @ W[(3, 5)]); link(hr, hc, W24 @ W[(4, 5)])
    bc = b[5] + b[3] @ W[(3, 5)] + b[4] @ W[(4, 5)]
    for k, d_ in enumerate(hc):
        c.change_bias(d_, float(bc[k]))
    link(ins, outs, W[(0, 6)]); link(hl, outs, W13 @ W[(3, 6)]); link(hr, outs, W24 @ W[(4, 6)]); link(hc, outs, W[(5, 6)])
    bo = b[6] + b[3] @ W[(3, 6)] + b[4] @ W[(4, 6)]
    for k, d_ in enumerate(outs):
        c.change_bias(d_, float(bo[k]))
    return c
