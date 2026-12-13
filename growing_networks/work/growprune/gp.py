"""growprune: a grow-when-stalled-then-remove policy with every choice a setting.

Built only from core operations (network.py) and helpers in work/growth/ma.py.
Policy settings (dict P), defaults = the policy that found C2 (see handoff):
  window   steps over which the error must fall by `drop` or learning counts as stalled
  drop     0.01
  gate     if True, do not add while the slope size is still growing (an escape is under way)
  start    'aligned' | 'random' | 'zero_out' | 'copy'
  ncand    number of candidate neurons for 'aligned' (24 in the original)
  scale    spread of random incoming weights (random / zero_out / copy noise)
  n_add    neurons added at once
  max_hidden
Prune settings (dict Q): what ('none'|'nodes'|'both'), order, retrain steps, first_only
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "growing_networks/work/growth"))
from ma import *  # noqa  (train helpers, REP, tasks, fresh, score_col, importance, SAME_AB ...)
from align import candidate_node

ORIG = dict(window=100, drop=0.01, gate=True, start="aligned", ncand=24, scale=0.1, n_add=1, max_hidden=6)
ORIG_RANDOM = dict(window=200, drop=0.01, gate=False, start="random", ncand=24, scale=0.1, n_add=1, max_hidden=6)
PRUNE_ORIG = dict(what="both", node_order="importance", conn_order="weight", retrain=300, first_only=False)


def mastered(net, task):
    return score_col(net, task, 0) == 1.0


def add_neuron(net, x, y, rng, P, task):
    start = P["start"]
    ins = net.input_ids + net.hidden_ids
    outs = net.output_ids
    if start == "aligned":
        feed, W, b, sign, _ = candidate_node(net, x, y, rng, restarts=P["ncand"])
        new = net.add_node(bias=b)
        for nid, w in zip(feed, W):
            net.add_connection(nid, new, float(w))
        for k, d in enumerate(outs):
            if sign[k] != 0:
                net.add_connection(new, d, float(0.1 * sign[k]))
        return new
    if start == "copy" and net.n_hidden > 0:
        src = net.hidden_ids[int(rng.integers(net.n_hidden))]
        new = net.add_node(bias=float(net.bias[net.index(src)]))
        for s in ins:
            if s != src and net.has_connection(s, src):
                w = net.weight[net.index(s), net.index(src)]
                net.add_connection(s, new, float(w + rng.normal(0, P["scale"])))
        for d in outs:
            if net.has_connection(src, d):
                w = net.weight[net.index(src), net.index(d)]
                net.add_connection(new, d, float(w + rng.normal(0, P["scale"] * 0.5)))
        return new
    new = net.add_node()
    sc = P["scale"] if start != "zero_out" else 0.3
    for s in ins:
        net.add_connection(s, new, float(rng.normal(0, sc)))
    for d in outs:
        net.add_connection(new, d, 0.0 if start == "zero_out" else float(rng.normal(0, sc)))
    return new


def grow(task, rng, P, max_steps=5000, net=None):
    """Returns (net, steps to mastery or None, grow_compute)."""
    if net is None:
        net = fresh(task.n_inputs, 1, rng)
    net.track_work = True
    x = REP.inputs(task)
    errs, gns, last = [], [], 0
    for step in range(1, max_steps + 1):
        if mastered(net, task):
            return net, step - 1
        y = REP.targets(task)
        loss = P.get("loss", "squared")
        e, gw, gb = net.error_and_slopes(x, y, loss=loss)
        g = float(np.sqrt((gw ** 2).sum() + (gb ** 2).sum()))
        errs.append(e); gns.append(g)
        net.gradient_step(x, y, 0.5, loss=loss)
        if mastered(net, task):
            return net, step
        w = P["window"]
        if step - last >= w and step >= w and errs[-1] > (1 - P["drop"]) * errs[-w]:
            esc = P["gate"] and len(gns) > 50 and gns[-1] > 1e-8 and gns[-1] > 1.05 * gns[-51]
            if not esc and net.n_hidden < P["max_hidden"]:
                for _ in range(P["n_add"]):
                    if net.n_hidden < P["max_hidden"]:
                        add_neuron(net, x, y, rng, P, task)
                last = step
    return net, None


def retrain_ok(net, task, steps):
    """Does the network master the task after at most `steps` gradient steps? Mutates net (a copy)."""
    x, y = REP.inputs(task), REP.targets(task)
    if mastered(net, task):
        return True
    for _ in range(steps):
        net.gradient_step(x, y, 0.5)
        if mastered(net, task):
            return True
    return False


def _act_means(net, task):
    net.run(REP.inputs(task))
    return np.abs(net._act).mean(0)


def node_candidates(net, task, order):
    hid = list(net.hidden_ids)
    if order == "importance":     # smallest score drop when silenced
        imp = importance(net, task, 0)
        return sorted(hid, key=lambda n: imp[n])
    if order == "out":            # smallest total outgoing strength
        def f(n):
            i = net.index(n)
            return sum(abs(net.weight[i, j]) for j in range(net.n_nodes) if net.exists[i, j])
        return sorted(hid, key=f)
    if order == "active":         # least active (mean |output|)
        a = _act_means(net, task)
        return sorted(hid, key=lambda n: a[net.index(n)])
    return hid                    # 'each': in creation order


def conn_candidates(net, task, order):
    cs = list(net.connections())     # (src, dst, w, p)
    if order == "weight":
        return sorted(cs, key=lambda c: abs(c[2]))
    if order == "active":
        a = _act_means(net, task)
        return sorted(cs, key=lambda c: abs(c[2]) * a[net.index(c[0])])
    return cs


def prune(net, task, Q):
    """Remove by trial. Returns (net, compute spent trying)."""
    spent = 0
    R = Q["retrain"]

    def trial(cand_fn, R=R):
        nonlocal spent
        cand = cand_fn()
        m0, a0 = cand.compute()
        ok = retrain_ok(cand, task, R)
        m1, a1 = cand.compute()
        spent += (m1 - m0) + (a1 - a0)
        return cand, ok

    # a trial also pays for the forward pass that checks mastery; count it once per trial
    def removing_nodes(net):
        while True:
            took = False
            for n in node_candidates(net, task, Q["node_order"]):
                def mk(n=n):
                    c = net.copy(); c.track_work = True; c.remove_node(n); return c
                cand, ok = trial(mk)
                if ok:
                    net, took = cand, True
                    break
                if Q["first_only"]:
                    break
            if not took:
                return net

    def removing_conns(net):
        while True:
            took = False
            for (s, d, w, p) in conn_candidates(net, task, Q["conn_order"]):
                def mk(s=s, d=d):
                    c = net.copy(); c.track_work = True; c.remove_connection(s, d); return c
                cand, ok = trial(mk, Q.get('conn_retrain', R))
                if ok:
                    net, took = cand, True
                    break
                if Q["first_only"]:
                    break
            if not took:
                return net

    if Q["what"] in ("nodes", "both"):
        net = removing_nodes(net)
    if Q["what"] in ("conns", "both"):
        net = removing_conns(net)
    return net, spent


def run(task, seed, P, Q=None, max_steps=5000):
    rng = np.random.default_rng(seed)
    net, st = grow(task, rng, P, max_steps)
    m, a = net.compute()
    out = dict(steps=st, grown_hidden=net.n_hidden, grown_conn=net.n_connections, grow_compute=m + a)
    if Q is not None and Q["what"] != "none" and st is not None:
        net, spent = prune(net, task, Q)
    else:
        spent = 0
    out.update(prune_compute=spent, hidden=net.n_hidden, conn=net.n_connections, learned=int(st is not None and mastered(net, task)))
    return out
