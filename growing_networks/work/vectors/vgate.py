"""Version 2 of the node vector: a gate. Each task t has one gate per hidden node, gamma = sigmoid(G[h, t]); with one-hot task vectors the
product e_v . z_t is just the entry G[h, t], so the gate parameters are the node vectors. The node's activation is gamma * tanh(...), for every
reader of the node. Gates of a task are learned only while that task is taught and are fixed afterwards. No node is ever frozen.
"""
import numpy as np
from vlib import *


def sigm(g):
    return 1.0 / (1.0 + np.exp(-g))


def acc_gated(net, x, Y, t, G):
    gate = sigm(G[:net.H, t])
    a = net.forward(x, outs=[t], gate=gate)
    return float(((a[:, net.o_idx(t)] > 0) == (Y[:, t] > 0)).mean())


def active_connections(net, t, gate, thr=0.1):
    """Connections actually computed for task t: sources that are inputs or gated-on hidden nodes."""
    lim = net.n_in + net.H
    on = np.ones(lim, dtype=bool)
    on[net.n_in:] = gate >= thr
    c = int((net.M[:lim, :lim] & on[:, None] & on[None, :]).sum())
    o = net.o_idx(t)
    c += int((net.M[:lim, o] & on).sum())
    return c


def learn_task_gated(net, x, Y, t, G, g0, led, rate=0.5, rate_g=0.5, sparse=0.0, window=100, max_steps=3000, wiring=wire_all, eta=0.05):
    Q = x.shape[0]
    net.start_task(t, list(range(net.H)))
    g = np.full(net.H, float(g0))
    best_wrong, best_at, last = 10 ** 9, 0, 0
    sgn = Y[:, t] > 0
    est = None
    for step in range(1, max_steps + 1):
        gate = sigm(g)
        gW, gb, attr, out, e = net.fwd_bwd(x, Y[:, t], t, want_attr=True, gate=gate)
        led.compute += 3.0 * Q * active_connections(net, t, gate)
        led.steps += 1
        est = attr.copy() if est is None or len(est) != len(attr) else (1 - eta) * est + eta * attr
        net.V[:net.H, t] = est
        wrong = int(((out > 0) != sgn).sum())
        if wrong == 0:
            G[:net.H, t] = g
            return step - 1, g
        if wrong < best_wrong:
            best_wrong, best_at = wrong, step
        gg = net._gate_grad * gate * (1 - gate) + sparse * gate * (1 - gate)
        net.apply(gW, gb, rate)
        g = g - rate_g * gg
        if step - max(last, best_at) >= window and net.H < net.hmax:
            src = wiring(net, t, est)
            net.add_hidden(src, t, x, Y[:, t] - out)
            led.other(24 * Q * len(src))
            g = np.append(g, 2.0)
            est = np.append(est, 0.0)
            last = step
            best_wrong, best_at = 10 ** 9, step
    G[:net.H, t] = g
    return None, g


def run_gated(seed, Y, n_in, g0=0.0, sparse=0.0, hmax=64, max_steps=3000, marks=(8, 16, 32)):
    rng = np.random.default_rng(seed)
    K = Y.shape[1]
    x = truth_table_inputs(n_in)
    Q = x.shape[0]
    net = Net(n_in, K, hmax, rng)
    G = np.zeros((hmax, K))
    led = Ledger()
    snaps, learned, on_share = {}, [], []
    for t in range(K):
        st, g = learn_task_gated(net, x, Y, t, G, g0, led, sparse=sparse, max_steps=max_steps)
        learned.append(st is not None)
        on_share.append(float((sigm(g) >= 0.1).mean()) if len(g) else 1.0)
        if (t + 1) in marks:
            acc = [acc_gated(net, x, Y, u, G) for u in range(t + 1)]
            for u in range(t + 1):
                led.compute += Q * active_connections(net, u, sigm(G[:net.H, u]))
            snaps[t + 1] = dict(hidden=net.H, learned_when_taught=int(sum(learned)), kept=int(sum(a == 1.0 for a in acc)), mean_acc=float(np.mean(acc)),
                                compute=led.compute, memory=net.n_connections() + net.H + t + 1 + net.H * (t + 1), on_share=float(np.mean(on_share)))
    return dict(snaps=snaps), net, G
