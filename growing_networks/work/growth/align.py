"""Cascade-style aligned node: incoming strengths chosen to correlate with the remaining error."""
import numpy as np


def candidate_node(net, x, y, rng, restarts=24, steps=80, lr=0.5):
    """Train `restarts` candidate nodes (fed by every non-output node) to correlate with the
    error that remains; return (feed node ids, input strengths, bias, output signs, score).
    This is the pull of a connection that does not exist yet (formal-language section 3)."""
    out = net.run(x)
    act = net._act
    feed = [j for j, k in enumerate(net.kind) if k != "out"]
    Z = act[:, feed]
    r = y.reshape(len(y), -1) - out
    rc = r - r.mean(0)
    denom = np.abs(rc).sum() + 1e-12
    W = rng.normal(0, 0.5, (restarts, Z.shape[1]))
    b = rng.normal(0, 0.3, restarts)
    for _ in range(steps):
        V = np.tanh(Z @ W.T + b)
        Vc = V - V.mean(0)
        s = np.sign(Vc.T @ rc)
        dZ = (rc @ s.T) * (1 - V ** 2)
        W += lr * (Z.T @ dZ).T / len(Z)
        b += lr * dZ.mean(0)
    V = np.tanh(Z @ W.T + b)
    Vc = V - V.mean(0)
    cov = Vc.T @ rc
    best = int(np.abs(cov).sum(1).argmax())
    return ([net.node_id[j] for j in feed], W[best], float(b[best]), np.sign(cov[best]),
            float(np.abs(cov[best]).sum() / denom))


def add_aligned_node(net, x, y, rng, out_scale=0.1, connect_all=False, **kw):
    """Add one hidden node with incoming strengths from the best candidate and small
    outgoing strengths signed to reduce the error. Built from operations 1 and 3 only."""
    feed, W, b, sign, _ = candidate_node(net, x, y, rng, **kw)
    new = net.add_node(bias=b)
    for nid, w in zip(feed, W):
        net.add_connection(nid, new, float(w))
    for k, d in enumerate(net.output_ids):
        if sign[k] != 0:
            net.add_connection(new, d, float(out_scale * sign[k]))
        elif connect_all:
            net.add_connection(new, d, 0.0)
    return new
