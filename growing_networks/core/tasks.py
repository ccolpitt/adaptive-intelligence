"""Tasks with exact right answers.

This file is the "task ladder" component (see components.json for its version).

A task here is a complete list of questions and their correct answers, stated
in plain values (True, False, later whole numbers). It says nothing about how
those values are shown to a network: that is the job of a representation (see
representations.py), and it is deliberately a separate, swappable piece,
because how a problem is posed is one of the things under study.

PROTECTED FILE. The evaluator trusts this file. Do not edit a task that
exists. To change a task, add a new one with a new name or version.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

VERSION = "0.1"


@dataclass(frozen=True)
class Task:
    name: str
    n_inputs: int
    n_outputs: int
    cases: tuple          # ((inputs...), (outputs...)) for EVERY possible question
    version: str = VERSION
    note: str = ""

    @property
    def key(self):
        return f"{self.name}@{self.version}"


def boolean_task(name, n_inputs, rule, note=""):
    """A true/false task defined by a rule over every combination of inputs."""
    cases = tuple((bits, (bool(rule(*bits)),))
                  for bits in product((False, True), repeat=n_inputs))
    return Task(name, n_inputs, 1, cases, note=note)


def boolean_function(n_inputs, number):
    """The numbered true/false function of n inputs.

    There are 2**(2**n) of them: 4 for one input, 16 for two, 256 for three,
    65,536 for four. `number` in binary is the answer column of the truth
    table, with the all-False row as the lowest bit. This gives a large family
    of related tasks, some to learn rules on and some held back to test them.
    """
    rows = list(product((False, True), repeat=n_inputs))
    if not 0 <= number < 2 ** len(rows):
        raise ValueError("number out of range for this many inputs")
    table = {bits: bool((number >> k) & 1) for k, bits in enumerate(rows)}
    cases = tuple((bits, (table[bits],)) for bits in rows)
    return Task(f"bool{n_inputs}_{number}", n_inputs, 1, cases)


# The first rungs, simplest first. Each adds one new demand.
COPY = boolean_task("copy", 1, lambda a: a, "answer is the input")
NOT = boolean_task("not", 1, lambda a: not a, "answer is the opposite of the input")
AND = boolean_task("and", 2, lambda a, b: a and b)
OR = boolean_task("or", 2, lambda a, b: a or b)
SAME = boolean_task("same", 2, lambda a, b: a == b,
                    "are the two inputs equal; the first rung a network with no hidden node cannot do")
DIFFERENT = boolean_task("different", 2, lambda a, b: a != b, "the opposite of same")
AND_THEN_OR = boolean_task("and_then_or", 3, lambda a, b, c: (a and b) or c, "(A and B) or C")
OR_THEN_AND = boolean_task("or_then_and", 3, lambda a, b, c: (a or b) and c, "(A or B) and C")

LADDER_V0 = (COPY, NOT, AND, OR, SAME, DIFFERENT, AND_THEN_OR, OR_THEN_AND)
BY_NAME = {t.name: t for t in LADDER_V0}
