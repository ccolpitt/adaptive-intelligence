"""Several tasks on one network: one output node per task (a representation choice,
stated here: all tasks share the inputs; task k is read from output column k).

Training task set `active` {column: task}: the error is computed only on active
columns (other columns' targets are set to the network's own answer, so they add
nothing). Everything is built from core operations and core gradient_step math.
"""
import numpy as np
from lib import *
from align import add_aligned_node
from growing_networks.core.tasks import boolean_task

# 3-input task rungs defined here (core/tasks.py is protected; new tasks live in own folder)
SAME_AB = boolean_task("same_ab", 3, lambda a, b, c: a == b, "a equals b; c ignored")
SAME_BC = boolean_task("same_bc", 3, lambda a, b, c: b == c)
SAME_AC = boolean_task("same_ac", 3, lambda a, b, c: a == c)
AND3 = boolean_task("and3", 3, lambda a, b, c: a and b and c)
OR3 = boolean_task("or3", 3, lambda a, b, c: a or b or c)
AND_OR = boolean_task("and_then_or3", 3, lambda a, b, c: (a and b) or c)
PARITY3 = boolean_task("parity3", 3, lambda a, b, c: (a + b + c) % 2 == 1, "odd number of trues")
ALL3 = {t.name: t for t in (SAME_AB, SAME_BC, SAME_AC, AND3, OR3, AND_OR, PARITY3)}


def cols(net):
    return net.output_ids


def score_col(net, task, k, silence=()):
    out = net.run(REP.inputs(task), silence=silence)[:, k]
    ans = [bool(v > 0) for v in out]
    return float(np.mean([a == w[0] for a, (_, w) in zip(ans, task.cases)]))


def importance(net, task, k):
    base = score_col(net, task, k)
    return {n: base - score_col(net, task, k, silence=(n,)) for n in net.hidden_ids}


def masked_y(net, x, active):
    out = net.run(x)
    y = out.copy()
    for k, task in active.items():
        y[:, k] = REP.targets(task)[:, 0]
    return y


def all_mastered(net, active):
    return all(score_col(net, t, k) == 1.0 for k, t in active.items())


def add_node_for(net, rng, active, scale=0.3):
    outs = [net.output_ids[k] for k in active]
    return add_connected_node(net, rng, scale=scale,
                              sources=net.input_ids + net.hidden_ids, targets=outs)


def train_mt(net, active, rng, window=100, drop=0.01, gate=True, scale=0.3, rate=0.5,
             max_steps=5000, max_hidden=6, grow=True, aligned=False, connect_all=False):
    """Gradient steps on the active columns; grow by the gate rule. Returns steps to
    mastery of all active tasks (None if never)."""
    x = REP.inputs(next(iter(active.values())))
    errs, gns = [], []
    last = 0
    for step in range(1, max_steps + 1):
        if all_mastered(net, active):
            return step - 1
        y = masked_y(net, x, active)
        e, g = grad_norm(net, x, y)
        errs.append(e); gns.append(g)
        net.gradient_step(x, y, rate)
        if all_mastered(net, active):
            return step
        if grow and step - last >= window and step >= window and errs[-1] > (1 - drop) * errs[-window]:
            esc = gate and len(gns) > 50 and gns[-1] > 1e-8 and gns[-1] > 1.05 * gns[-51]
            if not esc and net.n_hidden < max_hidden:
                y = masked_y(net, x, active)   # round-two fix: target rebuilt AFTER the gradient step, so inactive columns have zero residual
                if aligned:
                    add_aligned_node(net, x, y, rng, connect_all=connect_all)
                else:
                    add_node_for(net, rng, active, scale)
                last = step
    return None


def set_plasticity_into(net, node, value):
    """Operation 10 applied to every connection into `node` and to its bias."""
    j = net.index(node)
    for s in range(net.n_nodes):
        if net.exists[s, j]:
            net.change_plasticity(value - net.plasticity[s, j], src=net.node_id[s], dst=node)
    net.change_plasticity(value - net.bias_plasticity[j], node=node)


def fresh(n_in, n_out, rng):
    net = Network(n_in, n_out, output_squash=REP.output_squash)
    connect_inputs_to_outputs(net, rng)
    return net
