"""Round two: rules for learning several skills on one network that may share hidden nodes.
Built on ma2.py (the fixed multi-task trainer). Nothing in core/ is changed.

Skills are columns: skill i is read from output column i. 'active' = {column: task}.
"""
import numpy as np
from ma2 import *

SEQ4 = [SAME_AB, SAME_BC, SAME_AC, PARITY3]
RETHINK_RATE, RETHINK_STEPS = 0.2, 12000
RESTARTS = 24
SELECT_FIT = None   # (top k candidates, fit steps) to choose the new node by error after a short fit
YARD4 = dict(hidden=3, connections=31)   # tasks agent, verify_multi.py


def candidate(net, x, y, rng, feed_ids, restarts=24, steps=80, lr=0.5, select_fit=None, x_in=None):
    """As align.candidate_node but the new node may be fed only by `feed_ids`."""
    out = net.run(x)
    act = net._act
    feed = [net.index(i) for i in feed_ids]
    Z = act[:, feed]
    r = y.reshape(len(y), -1) - out
    rc = r - r.mean(0)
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
    if select_fit is not None:
        order = np.argsort(-np.abs(cov).sum(1))[:select_fit[0]]
        errs = []
        for c in order:
            t = net.copy(); new = t.add_node(bias=float(b[c]))
            for nid, w in zip(feed_ids, W[c]):
                t.add_connection(nid, new, float(w))
            for k, d in enumerate(t.output_ids):
                if np.sign(cov[c])[k] != 0:
                    t.add_connection(new, d, float(0.1 * np.sign(cov[c])[k]))
            yy = np.asarray(y)
            for _ in range(select_fit[1]):
                t.gradient_step(x, yy, 0.5)
            errs.append(t.error_and_slopes(x, yy)[0])
        best = int(order[int(np.argmin(errs))])
    return W[best], float(b[best]), np.sign(cov[best])


def add_node(net, x, active, rng, only_inputs=False, to_active_only=False, out_scale=0.1):
    y = masked_y(net, x, active)
    feed_ids = net.input_ids if only_inputs else net.input_ids + net.hidden_ids
    W, b, sign = candidate(net, x, y, rng, feed_ids, restarts=RESTARTS, select_fit=SELECT_FIT, x_in=x)
    new = net.add_node(bias=b)
    for nid, w in zip(feed_ids, W):
        net.add_connection(nid, new, float(w))
    for k, d in enumerate(net.output_ids):
        if k in active and sign[k] != 0:
            net.add_connection(new, d, float(out_scale * sign[k]))
        elif not to_active_only:
            net.add_connection(new, d, 0.0)
    return new


def train(net, active, rng, window=100, drop=0.01, rate=0.5, max_steps=5000, max_hidden=6,
          grow=True, only_inputs=False, to_active_only=False, on_full=None, decay=0.0, on_stall=False):
    """ma2.train_mt with the new-node placement options. Returns steps, or None; with on_full='stop'
    returns 'full' at the moment a node would be added but the cap is reached."""
    x = REP.inputs(next(iter(active.values())))
    errs, gns, last = [], [], 0
    for step in range(1, max_steps + 1):
        if all_mastered(net, active):
            return step - 1
        y = masked_y(net, x, active)
        e, g = grad_norm(net, x, y)
        errs.append(e); gns.append(g)
        net.gradient_step(x, y, rate)
        if decay:
            net.change_all(-decay * net.weight, np.zeros_like(net.bias))   # operation 6: weaken every connection a little
        if all_mastered(net, active):
            return step
        if grow and step - last >= window and errs[-1] > (1 - drop) * errs[-window]:
            esc = len(gns) > 50 and gns[-1] > 1e-8 and gns[-1] > 1.05 * gns[-51]
            if not esc and on_stall:
                return 'stall', step
            if not esc and net.n_hidden < max_hidden:
                add_node(net, x, active, rng, only_inputs, to_active_only)
                last = step
            elif not esc and on_full == 'stop':
                return 'full', step
    return None


def dependence_silence(net, tasks_by_col):
    """node -> max drop in any old skill's score when the node is silenced (one pass per node)."""
    dep = {n: 0.0 for n in net.hidden_ids}
    for k, t in tasks_by_col.items():
        for n, imp in importance(net, t, k).items():
            dep[n] = max(dep[n], imp)
    return dep


def sensitivity(net, tasks_by_col):
    """node -> how strongly old skills' outputs respond to the node's incoming connections and bias,
    from ONE backward pass per old skill (not per node): sum of |d output / d weight| over
    the node's incoming connections and bias, averaged over the questions, taken as the max over skills.
    Uses error_and_slopes with a target one unit below the output of the skill's column."""
    x = REP.inputs(next(iter(tasks_by_col.values())))
    out = net.run(x)
    sens = {n: 0.0 for n in net.hidden_ids}
    for k in tasks_by_col:
        y = out.copy(); y[:, k] -= 1.0
        _, gw, gb = net.error_and_slopes(x, y)
        for n in net.hidden_ids:
            j = net.index(n)
            s = (np.abs(gw[:, j]) * net.exists[:, j]).sum() + abs(gb[j])
            sens[n] = max(sens[n], float(s))
    return sens


def freeze_into(net, nodes):
    for n in nodes:
        set_plasticity_into(net, n, 0.0)


def kept(net, seq):
    return [score_col(net, t, j) for j, t in enumerate(seq)]


def examples_of(steps, active):
    return (steps if steps is not None else 5000) * len(next(iter(active.values())).cases) * len(active)


# ---------------------------------------------------------------- removal and merging
def joint_ok(net, active, steps=300):
    return train(net, active, np.random.default_rng(0), grow=False, max_steps=steps) is not None


def prune_joint(net, active, with_connections=True, steps=300):
    """Remove each hidden node (least important first) then each connection (weakest first), keeping a
    removal if joint gradient descent on ALL active skills re-masters within `steps`.
    One pass per kind, repeated while something was removed. Returns (net, trial steps spent)."""
    spent = 0

    def ok(c):
        nonlocal spent
        c = c.copy()
        s = train(c, active, np.random.default_rng(0), grow=False, max_steps=steps)
        spent += steps if s is None else s
        return c if s is not None else None
    changed = True
    while changed:
        changed = False
        imp = {n: 0.0 for n in net.hidden_ids}
        for k, t in active.items():
            for n, v in importance(net, t, k).items():
                imp[n] = max(imp[n], v)
        for n in sorted(net.hidden_ids, key=lambda n: imp[n]):
            if n not in net.hidden_ids:
                continue
            cand = net.copy(); cand.remove_node(n)
            r = ok(cand)
            if r is not None:
                net = r; changed = True; break
    if with_connections:
        changed = True
        while changed:
            changed = False
            for (s_, d_, w_, p_) in sorted(net.connections(), key=lambda c: abs(c[2])):
                if not net.has_connection(s_, d_):
                    continue
                cand = net.copy(); cand.remove_connection(s_, d_)
                r = ok(cand)
                if r is not None:
                    net = r; changed = True
    return net, spent


def merge_similar(net, active, thresh=0.9, steps=300):
    """Merge two hidden nodes whose answers over the questions nearly agree (|correlation| > thresh):
    the second is removed and its outgoing strengths are added to the first (sign-flipped if the
    two are opposite). Kept if all skills are re-mastered within `steps`. Returns (net, spent, merges)."""
    spent, merges = 0, 0
    x = REP.inputs(next(iter(active.values())))
    done = False
    while not done:
        done = True
        net.run(x)
        act = net._act
        ids = net.hidden_ids
        pairs = []
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                va, vb = act[:, net.index(ids[a])], act[:, net.index(ids[b])]
                if va.std() < 1e-9 or vb.std() < 1e-9:
                    c = 1.0 if np.allclose(va, vb) else 0.0
                else:
                    c = float(np.corrcoef(va, vb)[0, 1])
                if abs(c) > thresh:
                    pairs.append((abs(c), c, ids[a], ids[b]))
        for _, c, a, b in sorted(pairs, reverse=True):
            cand = net.copy()
            sgn = 1.0 if c > 0 else -1.0
            for d in cand.output_ids:
                wb = cand.weight[cand.index(b), cand.index(d)] if cand.has_connection(b, d) else 0.0
                if wb != 0.0:
                    if cand.has_connection(a, d):
                        cand.change_weight(a, d, sgn * wb)
                    else:
                        cand.add_connection(a, d, sgn * wb)
            cand.remove_node(b)
            s = train(cand, active, np.random.default_rng(0), grow=False, max_steps=steps)
            spent += steps if s is None else s
            if s is not None:
                net = cand; merges += 1; done = False
                break
    return net, spent, merges


# ---------------------------------------------------------------- the arms
def run_sequence(arm, seed, seq=SEQ4, cap=6, tail=None):
    """Learn `seq` in order on one network. Returns dict of measures. `tail` = extra tasks after."""
    if arm.startswith('cap'):
        cap = int(arm[3]) if arm[3].isdigit() else 3
        arm = arm[:3] + arm[4:] if arm[3].isdigit() else arm
    rng = np.random.default_rng(seed)
    n_out = len(seq)
    net = fresh(3, n_out, rng)
    examples, steps_l, extra = 0, [], 0
    if arm in ("joint", "joint_prune", "joint_prune_nodes", "joint_merge"):
        active = {j: t for j, t in enumerate(seq)}
        st = train(net, active, rng, max_hidden=cap)
        examples += examples_of(st, active); steps_l.append(st)
        if arm == "joint_prune":
            net, sp = prune_joint(net, active); examples += sp * 8 * len(active)
        if arm == "joint_prune_nodes":
            net, sp = prune_joint(net, active, with_connections=False); examples += sp * 8 * len(active)
        if arm == "joint_merge":
            net, sp, extra = merge_similar(net, active); examples += sp * 8 * len(active)
        return finish(net, seq, steps_l, examples, extra)
    marks = []
    for i, t in enumerate(seq):
        marks.append(examples)
        old = {j: seq[j] for j in range(i)}
        active = {i: t}
        kw = dict(max_hidden=cap)
        if i > 0 and arm in ("freeze_read", "cap_freeze", "cap_unfreeze", "cap_rethink"):
            dep = dependence_silence(net, old)
            freeze_into(net, [n for n, v in dep.items() if v > 0])
        if i > 0 and arm == "graded":
            dep = dependence_silence(net, old)
            for n, v in dep.items():
                if v > 0:
                    set_plasticity_into(net, n, max(0.0, 1.0 - v))
        if i > 0 and arm == "pull_freeze":
            sens = sensitivity(net, old)
            freeze_into(net, [n for n, v in sens.items() if v > 0.05 * max(sens.values())])
        if arm == "keep_apart":
            if i > 0:
                freeze_into(net, net.hidden_ids)
                for n in net.hidden_ids:      # the new skill's output may not read old nodes
                    if net.has_connection(n, net.output_ids[i]):
                        net.weight[net.index(n), net.index(net.output_ids[i])] = 0.0
                        net.plasticity[net.index(n), net.index(net.output_ids[i])] = 0.0
            kw.update(only_inputs=True, to_active_only=False)
        if arm in ("cap_rethink", "cap_rethink_plain"):
            kw.update(on_full='stop')
        st = train(net, active, rng, **kw)
        if isinstance(st, tuple):          # full and stalled: rethink everything jointly at a lower rate
            examples += examples_of(st[1], active)
            for n in net.hidden_ids:
                set_plasticity_into(net, n, 1.0)
            allact = {j: seq[j] for j in range(i + 1)}
            st2 = train(net, allact, rng, grow=False, max_steps=RETHINK_STEPS, rate=RETHINK_RATE)
            extra += 1
            examples += examples_of(st2, allact)
            st = st2
            steps_l.append(st)
            continue
        if st is None and arm == "cap_unfreeze" and net.n_hidden >= cap:
            # full and stalled: unfreeze the least depended-on node; revisit only the skills that depend on it
            dep_node = {n: 0.0 for n in net.hidden_ids}
            who = {n: [] for n in net.hidden_ids}
            for k, ot in old.items():
                for n, v in importance(net, ot, k).items():
                    if v > 0:
                        dep_node[n] += v; who[n].append(k)
            n0 = min(net.hidden_ids, key=lambda n: dep_node[n])
            set_plasticity_into(net, n0, 1.0)
            act2 = dict(active); act2.update({k: old[k] for k in who[n0]})
            st2 = train(net, act2, rng, max_hidden=cap, max_steps=3000)
            examples += examples_of(st2, act2) - examples_of(st2, active)
            st = st2
        elif st is None and arm in ("cap_freeze",):
            pass
        examples += examples_of(st, active)
        steps_l.append(st)
    if arm == "plain_prune":
        active = {j: t for j, t in enumerate(seq)}
        net, sp = prune_joint(net, active); examples += sp * 8 * len(active)
    if arm == "plain_merge":
        active = {j: t for j, t in enumerate(seq)}
        net, sp, extra = merge_similar(net, active); examples += sp * 8 * len(active)
    r, net = finish(net, seq, steps_l, examples, extra)
    r['last_examples'] = (r['examples'] - marks[-1]) if arm not in ('plain_prune', 'plain_merge') else None
    return r, net


def finish(net, seq, steps_l, examples, extra=0):
    k = kept(net, seq)
    return dict(mastered_each=int(all(s is not None for s in steps_l)), kept_mean=float(np.mean(k)),
                kept_min=float(np.min(k)), all_kept=int(min(k) == 1.0), hidden=net.n_hidden,
                connections=net.n_connections, conn_nonzero=int(((np.abs(net.weight)>1e-12)&net.exists).sum()), examples=examples, extra=extra, last_steps=(steps_l[-1] if steps_l and steps_l[-1] is not None else 5000),
                hidden_over_yard=net.n_hidden - YARD4["hidden"], conn_over_yard=net.n_connections - YARD4["connections"]), net


def run_rethink_first(seed, seq=SEQ4, cap=6, budget=12000, rate=0.2, protect=True):
    """No node cap needed. Skills in order; freeze-and-read while learning the newest. When the newest skill
    stalls (the usual wait and gradient test), FIRST try to fit it by training every skill so far jointly
    (everything unfrozen, rate `rate`, up to `budget` steps, no new node); only if that fails add a node and go on.
    Returns (measures, net)."""
    rng = np.random.default_rng(seed)
    net = fresh(3, len(seq), rng)
    examples, steps_l, tries, wins = 0, [], 0, 0
    for i, t in enumerate(seq):
        old = {j: seq[j] for j in range(i)}
        active = {i: t}
        if i > 0 and protect:
            dep = dependence_silence(net, old)
            freeze_into(net, [n for n, v in dep.items() if v > 0])
        st = None
        for _ in range(cap + 2):
            st = train(net, active, rng, max_hidden=cap, on_stall=True)
            if not isinstance(st, tuple):
                examples += examples_of(st, active)
                break
            examples += examples_of(st[1], active)
            if i == 0:
                add_node(net, REP.inputs(t), active, rng); continue
            if net.n_hidden >= cap:
                break
            tries += 1
            saved = net.copy()
            for n in net.hidden_ids:
                set_plasticity_into(net, n, 1.0)
            allact = {j: seq[j] for j in range(i + 1)}
            st2 = train(net, allact, rng, grow=False, max_steps=budget, rate=rate)
            examples += examples_of(st2, allact)
            if st2 is not None:
                wins += 1; st = st2; break
            net = saved                      # rethink failed: undo it, add a node, go on
            add_node(net, REP.inputs(t), active, rng)
        if isinstance(st, tuple):
            st = None
        steps_l.append(None if isinstance(st, tuple) else st)
    res, net = finish(net, seq, steps_l, examples, tries)
    res["extra"] = tries; res["wins"] = wins
    return res, net
