"""Ways of showing a task's values to a network, and reading its answer back.

This file is the "representation" component (see components.json).

A task is stated in plain values. A network only has numbers on input nodes
and numbers on output nodes. A representation is the translation in both
directions. There is no neutral choice: every translation builds in some
assumption. So the representation is recorded with every experiment and is
itself something to experiment on. New representations are added here (or in
an agent's own folder first) with a new name; existing ones are not edited.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

VERSION = "0.1"


@dataclass(frozen=True)
class Representation:
    name: str
    encode: Callable      # one plain value -> the number put on a node
    decode: Callable      # the number read off an output node -> a plain value
    output_squash: str    # the squashing function the output nodes should use
    version: str = VERSION
    note: str = ""

    @property
    def key(self):
        return f"{self.name}@{self.version}"

    def inputs(self, task):
        return np.array([[self.encode(v) for v in ins] for ins, _ in task.cases], float)

    def targets(self, task):
        return np.array([[self.encode(v) for v in outs] for _, outs in task.cases], float)

    def read(self, outputs):
        """Turn the network's output numbers back into plain values."""
        return [tuple(self.decode(v) for v in row) for row in np.asarray(outputs)]


# True is +1 and False is -1. The answer is read by its sign.
SIGNED = Representation(
    "signed", lambda v: 1.0 if v else -1.0, lambda x: bool(x > 0), "tanh",
    note="True = +1, False = -1; read the sign")

# True is 1 and False is 0. The answer is read by which side of one half it is.
ZERO_ONE = Representation(
    "zero_one", lambda v: 1.0 if v else 0.0, lambda x: bool(x > 0.5), "sigmoid",
    note="True = 1, False = 0; read which side of 0.5")

BY_NAME = {r.name: r for r in (SIGNED, ZERO_ONE)}
