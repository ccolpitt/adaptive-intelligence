"""Learned codes: every number gets `d` free numbers, adjusted by the same
error signal as the connections (own copy of the backward pass so the slope
at the input nodes is available; the connection slopes are checked equal to
the core's)."""

from __future__ import annotations

from numtasks import *  # noqa: F401,F403
from numtasks import NumberRep
from growing_networks.core.network import SQUASH


def slopes_with_inputs(net, x, y):
    """Same as Network.error_and_slopes, but also returns the slope at each
    input node (how the error would change if that input value moved)."""
    y = np.asarray(y, float)
    out = net.run(x)
    act = net._act
    n_cases = act.shape[0]
    diff = out - y
    error = float(0.5 * (diff ** 2).sum() / n_cases)
    d_act = np.zeros_like(act)
    out_pos = [j for j, k in enumerate(net.kind) if k == "out"]
    d_act[:, out_pos] = diff / n_cases
    w = net.weight * net.exists
    g_w = np.zeros_like(net.weight)
    g_b = np.zeros_like(net.bias)
    for j in range(net.n_nodes - 1, -1, -1):
        kind = net.kind[j]
        if kind == "in":
            continue
        slope = SQUASH[net.hidden_squash if kind == "hid" else net.output_squash][1]
        d_z = d_act[:, j] * slope(act[:, j])
        g_b[j] = d_z.sum()
        g_w[:j, j] = act[:, :j].T @ d_z
        d_act[:, :j] += np.outer(d_z, w[:j, j])
    for i in out_pos:
        g_w[i, :] = 0.0
    return error, g_w, g_b, d_act[:, :net.n_inputs]


def check_against_core(seed=0):
    rng = np.random.default_rng(seed)
    rep = MAGNITUDE
    net = make_net(2, 3, rng, 0.5, "identity")
    x, y = rep.inputs(EQUAL), rep.targets(EQUAL)
    e0, g0, b0 = net.error_and_slopes(x, y)
    e1, g1, b1, _ = slopes_with_inputs(net, x, y)
    return float(abs(e0 - e1) + np.abs(g0 - g1).max() + np.abs(b0 - b1).max())


def train_codes(task, d, h, seed, rate, max_steps, check_every=10, code_scale=0.5, init_scale=0.5):
    """Train network and codes together until every question is right.
    Returns dict(steps, codes, init_codes)."""
    rng = np.random.default_rng(seed)
    codes = rng.normal(0, code_scale, (N, d))
    init_codes = codes.copy()
    net = make_net(2 * d, h, rng, init_scale, "identity")
    rep = NumberRep("learned", codes)      # shares the array: updates are seen
    rep.table = codes
    a_idx = np.array([c[0][0] for c in task.cases])
    b_idx = np.array([c[0][1] for c in task.cases])
    y = rep.targets(task)
    steps = None
    for step in range(1, max_steps + 1):
        x = np.concatenate([codes[a_idx], codes[b_idx]], axis=1)
        _, g_w, g_b, g_in = slopes_with_inputs(net, x, y)
        net.change_all(-rate * g_w, -rate * g_b)
        np.add.at(codes, a_idx, -rate * g_in[:, :d])
        np.add.at(codes, b_idx, -rate * g_in[:, d:])
        if step % check_every == 0 and evaluator.score(net, task, rep)["mastered"]:
            steps = step
            break
    return {"steps": steps, "codes": codes.copy(), "init_codes": init_codes, "net": net}


# ------------------------------------------------------------ measuring codes
def _ranks(v):
    order = np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)
    # average ranks for ties
    for val in np.unique(v):
        m = v == val
        order[m] = order[m].mean()
    return order


def spearman(a, b):
    ra, rb = _ranks(np.asarray(a, float)), _ranks(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def code_measures(codes):
    """Plain measures of whether codes form a number line.
    order: largest |Spearman| between the number and any principal direction of the codes.
    distance: Spearman between |a-b| and the distance between the two codes.
    shift: mean cosine between consecutive steps code(a+1)-code(a); 1 means
           'adding one' moves the code the same way every time.
    spread: smallest distance between two different codes / mean distance."""
    c = codes - codes.mean(0)
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    pc1 = c @ vt[0]
    vals = np.arange(len(codes))
    order = max(abs(spearman(c @ vt[k], vals)) for k in range(vt.shape[0]))
    pairs = [(a, b) for a in range(len(codes)) for b in range(a + 1, len(codes))]
    dist = [np.linalg.norm(codes[a] - codes[b]) for a, b in pairs]
    distance = spearman([b - a for a, b in pairs], dist)
    steps = codes[1:] - codes[:-1]
    cos = []
    for i in range(len(steps) - 1):
        n1, n2 = np.linalg.norm(steps[i]), np.linalg.norm(steps[i + 1])
        cos.append(float(steps[i] @ steps[i + 1] / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0)
    return {"order": order, "order_pc1": abs(spearman(c @ vt[0], vals)), "distance": distance, "shift": float(np.mean(cos)),
            "spread": float(min(dist) / np.mean(dist)),
            "variance_share_pc1": float(s[0] ** 2 / (s ** 2).sum())}
