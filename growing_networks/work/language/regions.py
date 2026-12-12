"""Addresses and regions (wiki/Formal definitions.md section 8; docs/formal-language.md 0.5, section 5.1).

All functions take the network as `E`, a boolean matrix with E[i, j] true when there is a connection from node i to node j, and
(optionally) `D`, an integer matrix of delays (0 when missing). Nodes are numbered 0..n-1 here; the interpreter maps its permanent
node identifiers to these positions. A connection counts as a path step whatever its delay, except in `depth`, which follows
delay-0 connections only (a delayed connection does not make a node deeper, it makes it read the past).
"""
from collections import deque
import numpy as np


def depth(E, D=None):
    """Longest delay-0 path ending at each node, counted from the nodes that have no delay-0 connection arriving
    (the inputs, and any node fed only through delays). Needs the delay-0 connections to contain no loop."""
    n = E.shape[0]
    E0 = E & (D == 0) if D is not None else E
    indeg = E0.sum(0).astype(int)
    d = np.zeros(n, int)
    q = deque(i for i in range(n) if indeg[i] == 0)
    seen = 0
    while q:
        i = q.popleft()
        seen += 1
        for j in np.nonzero(E0[i])[0]:
            d[j] = max(d[j], d[i] + 1)
            indeg[j] -= 1
            if indeg[j] == 0:
                q.append(j)
    if seen != n:
        raise ValueError("the delay-0 connections contain a loop")
    return d


def _reach(adj, start):
    seen, q = set(), deque(start)
    while q:
        i = q.popleft()
        for j in np.nonzero(adj[i])[0]:
            if j not in seen:
                seen.add(int(j))
                q.append(int(j))
    return seen


def input_cone(E, nodes, inclusive=False):
    """anc: every node with a path to a node of `nodes` (the nodes of `nodes` themselves only if inclusive or reachable from another)."""
    got = _reach(E.T, list(nodes))
    return got | set(nodes) if inclusive else got


def output_cone(E, nodes, inclusive=False):
    """desc: every node a node of `nodes` has a path to."""
    got = _reach(E, list(nodes))
    return got | set(nodes) if inclusive else got


def distances(E, source):
    """Number of connections on the shortest path from `source` to each node, in either direction (inf when none)."""
    n = E.shape[0]
    adj = E | E.T
    dist = np.full(n, np.inf)
    dist[source] = 0
    q = deque([source])
    while q:
        i = q.popleft()
        for j in np.nonzero(adj[i])[0]:
            if dist[j] == np.inf:
                dist[j] = dist[i] + 1
                q.append(int(j))
    return dist


def ball(E, nodes, k):
    """N_k: the nodes within k connections (either direction) of any node of `nodes`, the nodes themselves included."""
    best = np.full(E.shape[0], np.inf)
    for s in nodes:
        best = np.minimum(best, distances(E, s))
    return {int(i) for i in np.nonzero(best <= k)[0]}


def attribution(net, x, y):
    """A(v, T) for every node: the mean over the questions of |a_v * d loss_i / d a_v|, where loss_i is the loss of question i alone
    (half the squared difference, summed over outputs). One backward pass; returns an array over node positions."""
    from growing_networks.core.network import SQUASH
    out = net.run(x)
    act = net._act
    y = np.asarray(y, float).reshape(act.shape[0], -1)
    d_act = np.zeros_like(act)
    out_pos = [j for j, k in enumerate(net.kind) if k == "out"]
    d_act[:, out_pos] = out - y
    w = net.weight * net.exists
    for j in range(net.n_nodes - 1, -1, -1):
        kind = net.kind[j]
        if kind == "in":
            continue
        slope = SQUASH[net.hidden_squash if kind == "hid" else net.output_squash][1]
        d_z = d_act[:, j] * slope(act[:, j])
        d_act[:, :j] += np.outer(d_z, w[:j, j])
    return np.abs(act * d_act).mean(0)
