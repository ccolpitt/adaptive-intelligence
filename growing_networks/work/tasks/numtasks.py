"""Whole-number tasks and several ways of showing a number (own folder)."""
from __future__ import annotations

from common import *  # noqa: F401,F403
from growing_networks.core.tasks import Task

N = 8   # values 0..7


def number_task(name, rule, values=range(N)):
    cases = tuple(((a, b), (bool(rule(a, b)),)) for a in values for b in values)
    return Task(name, 2, 1, cases)


EQUAL = number_task("equal0-7", lambda a, b: a == b)
EQUAL_TRAIN = number_task("equal0-5", lambda a, b: a == b, values=range(6))
HELD = tuple(c for c in EQUAL.cases if max(c[0]) >= 6)
EQUAL_HELD = Task("equal_heldout", 2, 1, HELD)
EQUAL_HELD_TRUE = Task("equal_heldout_true", 2, 1, tuple(c for c in HELD if c[1][0]))
EQUAL_HELD_FALSE = Task("equal_heldout_false", 2, 1, tuple(c for c in HELD if not c[1][0]))
SUCC = number_task("plus_one0-7", lambda a, b: b == a + 1)
SUCC_TRAIN = number_task("plus_one0-5", lambda a, b: b == a + 1, values=range(6))


class NumberRep:
    """Shows each of the two numbers with `table[value]` (a row of numbers),
    the two rows side by side; one signed output node."""
    output_squash = "tanh"
    version = "0.1"

    def __init__(self, name, table):
        self.name = name
        self.table = np.asarray(table, float)
        self.width = self.table.shape[1]

    @property
    def key(self):
        return f"{self.name}@{self.version}"

    def inputs(self, task):
        return np.array([np.concatenate([self.table[a], self.table[b]]) for (a, b), _ in task.cases])

    def targets(self, task):
        return np.array([[1.0 if o[0] else -1.0] for _, o in task.cases])

    def read(self, outputs):
        return [(bool(x[0] > 0),) for x in np.asarray(outputs)]


MAGNITUDE = NumberRep("magnitude", [[v / 3.5 - 1.0] for v in range(N)])
ONE_HOT = NumberRep("one_hot", np.eye(N))
BINARY = NumberRep("binary", [[1.0 if (v >> k) & 1 else -1.0 for k in (2, 1, 0)] for v in range(N)])
THERMOMETER = NumberRep("thermometer", [[1.0 if v >= k else -1.0 for k in range(1, N)] for v in range(N)])
REPS = {r.name: r for r in (MAGNITUDE, ONE_HOT, BINARY, THERMOMETER)}


def n_in(rep):
    return 2 * rep.width
