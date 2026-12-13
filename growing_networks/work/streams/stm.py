"""Step 5: a real stream of symbols, on network 0.3 (growing_networks/core/network.py), against the same tasks at fixed positions.

Stream: the symbols arrive one at a time: a, operator, b, '='. The answer is asked for at the '=' step. Input nodes (13): digits 0..7,
operators 8..11, '=' 12. Fixed-position form (20 input nodes, one step): digit at position 1 (8), digit at position 2 (8), operator (4).
Both: 13 answer nodes (identity activation), cross-entropy of each node as a yes/no (network 0.3's cross-entropy), target +1 on the
right answer symbol and -1 on the others, Adam. The answer is the node with the largest output.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from growing_networks.core.network import Network
from sl import questions, OPS, NV

TASKS4 = [("add", 4), ("less", 8), ("equal", 8), ("succ", 8)]


def raw(tasks):
    A, B, O, Y = [], [], [], []
    for t, n in tasks:
        a, b, y = questions(t, n)
        A.append(a); B.append(b); O.append(np.full(len(a), OPS.index(t))); Y.append(y)
    return np.concatenate(A), np.concatenate(B), np.concatenate(O), np.concatenate(Y)


def targets(y):
    T = -np.ones((len(y), NV))
    T[np.arange(len(y)), y] = 1.0
    return T


def stream_data(tasks):
    a, b, o, y = raw(tasks)
    Q = len(a)
    xs = np.zeros((4, Q, 13))
    i = np.arange(Q)
    xs[0, i, a] = 1.0
    xs[1, i, 8 + o] = 1.0
    xs[2, i, b] = 1.0
    xs[3, :, 12] = 1.0
    ys = np.zeros((4, Q, NV))
    ys[3] = targets(y)
    mask = np.zeros((4, Q), bool)
    mask[3] = True
    return xs, ys, mask, y


def fixed_data(tasks):
    a, b, o, y = raw(tasks)
    Q = len(a)
    xs = np.zeros((1, Q, 20))
    i = np.arange(Q)
    xs[0, i, a] = 1.0
    xs[0, i, 8 + b] = 1.0
    xs[0, i, 16 + o] = 1.0
    ys = targets(y)[None]
    mask = np.ones((1, Q), bool)
    return xs, ys, mask, y


def build(kind, h, rng):
    n_in = 13 if kind == "stream" else 20
    net = Network(n_in, NV, hidden_squash="tanh", output_squash="identity")
    hid = [net.add_node() for _ in range(h)]
    for s in net.input_ids:
        for d in hid:
            net.add_connection(s, d, float(rng.normal(0, 0.5)))
    if kind == "stream":
        for s in hid:
            for d in hid:
                net.add_connection(s, d, float(rng.normal(0, 0.3)), delay=1)
    for s in hid:
        for d in net.output_ids:
            net.add_connection(s, d, float(rng.normal(0, 0.3)))
    net.track_work = True
    return net


def accuracy(net, xs, y):
    out = net.run_stream(xs)[-1]
    return float((out.argmax(1) == y).mean())


def train(net, xs, ys, mask, y, max_steps=4000, lr=0.02, test_every=10):
    m_w = np.zeros_like(net.weight); v_w = np.zeros_like(net.weight)
    m_b = np.zeros_like(net.bias); v_b = np.zeros_like(net.bias)
    ex = net.exists
    for t in range(1, max_steps + 1):
        err, g_w, g_b, _ = net.loss_and_gradients(xs, ys, mask, "cross_entropy")
        g_w = g_w * ex
        m_w = 0.9 * m_w + 0.1 * g_w; v_w = 0.999 * v_w + 0.001 * g_w ** 2
        m_b = 0.9 * m_b + 0.1 * g_b; v_b = 0.999 * v_b + 0.001 * g_b ** 2
        net.weight -= lr * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8) * ex
        net.bias -= lr * (m_b / (1 - 0.9 ** t)) / (np.sqrt(v_b / (1 - 0.999 ** t)) + 1e-8)
        net.work["update_mult"] += 4 * (int(ex.sum()) + int(len(net.bias)))
        net.work["update_add"] += 3 * (int(ex.sum()) + int(len(net.bias)))
        if t % test_every == 0 and accuracy(net, xs, y) >= 1.0:
            return t
    return None


def min_size(kind, tasks, seed, sizes=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20), max_steps=4000):
    xs, ys, mask, y = (stream_data if kind == "stream" else fixed_data)(tasks)
    for h in sizes:
        net = build(kind, h, np.random.default_rng(seed * 1000 + h))
        s = train(net, xs, ys, mask, y, max_steps)
        if s is not None:
            m, a = net.compute()
            return dict(hidden=h, steps=s, compute=m + a, memory=net.memory()["total"], connections=net.n_connections, mastered=1)
    return dict(hidden=None, steps=None, compute=None, memory=None, connections=None, mastered=0)
