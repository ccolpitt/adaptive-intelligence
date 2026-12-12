"""Shared helpers for the growth agent's experiments (own folder; core untouched)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.core import evaluator, representations, tasks  # noqa
from growing_networks.core.network import Network, add_connected_node, connect_inputs_to_outputs  # noqa
from swarm import protocol  # noqa

REP = representations.SIGNED
NEED = {"copy": 0, "not": 0, "and": 0, "or": 0, "same": 1, "different": 1,
        "and_then_or": 0, "or_then_and": 0}   # hidden nodes truly needed (from theory and g000)


def make_net(task, rng, hidden=0, scale=0.1):
    net = Network(task.n_inputs, task.n_outputs, output_squash=REP.output_squash)
    connect_inputs_to_outputs(net, rng)
    for _ in range(hidden):
        add_connected_node(net, rng, scale=scale)
    return net


def grad_norm(net, x, y):
    e, gw, gb = net.error_and_slopes(x, y)
    return e, float(np.sqrt((gw ** 2).sum() + (gb ** 2).sum()))


def candidate_correlation(net, x, y, rng, restarts=24, steps=80, lr=0.5):
    """Cascade-style pull of a node that does not exist yet: the best
    covariance (scaled to at most 1) that one new tanh node, fed by all inputs
    and hidden nodes, can reach with what the network still gets wrong."""
    out = net.run(x)
    act = net._act
    feed = [j for j, k in enumerate(net.kind) if k != "out"]
    Z = act[:, feed]
    r = y.reshape(len(y), -1) - out
    rc = r - r.mean(0)
    denom = np.abs(rc).sum() + 1e-12
    W = rng.normal(0, 1.0, (restarts, Z.shape[1]))
    b = rng.normal(0, 0.5, restarts)
    for _ in range(steps):
        V = np.tanh(Z @ W.T + b)
        Vc = V - V.mean(0)
        cov = Vc.T @ rc
        s = np.sign(cov)
        dV = rc @ s.T
        dZ = dV * (1 - V ** 2)
        W += lr * (Z.T @ dZ).T / len(Z)
        b += lr * dZ.mean(0)
    V = np.tanh(Z @ W.T + b)
    Vc = V - V.mean(0)
    return float(np.abs(Vc.T @ rc).sum(1).max() / denom)
