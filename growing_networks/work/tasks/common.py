"""Shared pieces for the `tasks` agent's experiments (own folder; nothing in
growing_networks/core is changed).

- Extra representations that quack like core Representation (inputs, targets,
  read, key), so the core evaluator can score them unchanged.
- A network builder with a fixed number of hidden nodes and full forward
  connections (inputs -> everything later, hidden -> later hidden and output).
- A trainer that uses core Network.gradient_step and stops at exact mastery.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from growing_networks.core import evaluator, representations, tasks  # noqa: E402
from growing_networks.core.network import Network  # noqa: E402

SIGNED = representations.SIGNED
ZERO_ONE = representations.ZERO_ONE


@dataclass(frozen=True)
class DualRail:
    """One input node per value: node 'true' is 1 when the value is True,
    node 'false' is 1 when it is False (so two nodes per yes/no variable).
    One output node, signed (+1 true, -1 false), read by its sign."""
    name: str = "dual_rail"
    version: str = "0.1"
    output_squash: str = "tanh"
    width: int = 2

    @property
    def key(self):
        return f"{self.name}@{self.version}"

    def inputs(self, task):
        rows = []
        for ins, _ in task.cases:
            r = []
            for v in ins:
                r += [1.0, 0.0] if v else [0.0, 1.0]
            rows.append(r)
        return np.array(rows, float)

    def targets(self, task):
        return np.array([[1.0 if o[0] else -1.0] for _, o in task.cases])

    def read(self, outputs):
        return [(bool(x[0] > 0),) for x in np.asarray(outputs)]


DUAL_RAIL = DualRail()
for _r in (SIGNED, ZERO_ONE):
    pass


def width_of(rep):
    return getattr(rep, "width", 1)


def make_net(n_in, n_hidden, rng, scale, output_squash="tanh", n_out=1):
    net = Network(n_in, n_out, hidden_squash="tanh", output_squash=output_squash)
    hid = [net.add_node() for _ in range(n_hidden)]
    for k, h in enumerate(hid):
        for s in net.input_ids:
            net.add_connection(s, h, float(rng.normal(0, scale)))
        for h0 in hid[:k]:
            net.add_connection(h0, h, float(rng.normal(0, scale)))
    for s in net.input_ids + hid:
        for o in net.output_ids:
            net.add_connection(s, o, float(rng.normal(0, scale)))
    return net


def train(net, task, rep, rate, max_steps, x=None, y=None, check_every=1):
    """Full-batch gradient descent until every question is right. Returns
    steps (None if never) . One step shows every question once."""
    x = rep.inputs(task) if x is None else x
    y = rep.targets(task) if y is None else y
    for step in range(1, max_steps + 1):
        net.gradient_step(x, y, rate)
        if step % check_every == 0 and evaluator.score(net, task, rep)["mastered"]:
            return step
    return None


def examples_from_steps(steps, task):
    return None if steps is None else steps * len(task.cases)
