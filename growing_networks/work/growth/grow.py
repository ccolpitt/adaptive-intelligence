"""A parameterised grow-when-stalled trainer. Every setting is one rule choice."""
import numpy as np
from lib import *


def train(task, rng, window=200, drop=0.01, gate_escape=False, init_scale=0.1, rate=0.5,
          max_steps=5000, max_hidden=6, net=None, x=None, y=None, stop_when=None):
    """Gradient steps plus: when error flat over `window` steps (and, if gate_escape,
    gradient norm not growing) and not mastered: add one connected hidden node.
    Returns (net, steps_to_mastery or None, info)."""
    if net is None:
        net = make_net(task, rng)
    x = REP.inputs(task) if x is None else x
    y = REP.targets(task) if y is None else y
    errs, gns = [], []
    last = 0
    for step in range(1, max_steps + 1):
        net.step = step
        e, g = grad_norm(net, x, y)
        errs.append(e); gns.append(g)
        net.gradient_step(x, y, rate)
        if evaluator.score(net, task, REP)["mastered"]:
            return net, step, {}
        if step - last >= window and step >= window and errs[-1] > (1 - drop) * errs[-window]:
            esc = gate_escape and len(gns) > 50 and gns[-1] > 1e-8 and gns[-1] > 1.05 * gns[-51]
            if not esc and net.n_hidden < max_hidden:
                add_connected_node(net, rng, scale=init_scale)
                last = step
    return net, None, {}
