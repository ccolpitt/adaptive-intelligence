"""Ladder version 1 (proposal). Every task lists every question and its
answer, with the same Task class as the core. Nothing here edits the core.

Run: python growing_networks/work/tasks/ladder_v1.py   -> prints sizes and
writes ladder_v1_questions.json (every question of every task).

Answers that are numbers are given as one yes/no per possible answer (output
node k is True exactly when the answer is k). The core evaluator already
scores that exactly: a question is right when every output node has the right
sign. So no change to the core is needed.
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from growing_networks.core.tasks import Task  # noqa: E402
from growing_networks.core import tasks as core_tasks  # noqa: E402
import yardstick  # noqa: E402


# ---------------------------------------------------------------- rung 1: yes/no
def boolean_rungs():
    """Every yes/no function of 1, 2 and 3 inputs, grouped by symmetry class.
    Renaming inputs, flipping an input, or flipping the answer gives a function
    of exactly the same difficulty, so a whole class is either for developing
    rules or for testing them, never split."""
    out = {}
    for n in (1, 2, 3):
        cl = yardstick.classes(n)
        out[n] = {rep: sorted(members) for rep, members in cl.items()}
    return out


# 3-input classes (named by their smallest member number); sizes are in the table
DEVELOPMENT_CLASSES_3 = [1, 3, 6, 7, 15, 23, 25, 60]
TEST_CLASSES_3 = [22, 24, 27, 30, 105]      # held back: includes 3-input parity (105)
CONSTANT_CLASS_3 = [0]


# ------------------------------------------------------------ number helpers
def answers_task(name, n_inputs, items, answer_values, note=""):
    """items: iterable of (inputs tuple, answer value). One output node per
    possible answer in answer_values."""
    cases = tuple((tuple(ins), tuple(ans == v for v in answer_values)) for ins, ans in items)
    return Task(name, n_inputs, len(answer_values), cases, note=note)


def yes_no(name, n_inputs, items, note=""):
    return Task(name, n_inputs, 1, tuple((tuple(i), (bool(a),)) for i, a in items), note=note)


# ---------------------------------------------------------- rung 2: whole numbers
V8 = range(8)
EQUAL = yes_no("n_equal", 2, (((a, b), a == b) for a in V8 for b in V8), "are the two numbers 0..7 equal")
PLUS_ONE_CHECK = yes_no("n_plus_one_check", 2, (((a, b), b == a + 1) for a in V8 for b in V8),
                        "is b exactly a + 1")
LESS = yes_no("n_less", 2, (((a, b), a < b) for a in V8 for b in V8), "is a smaller than b")
COMPARE = answers_task("n_compare", 2, (((a, b), (a > b) - (a < b)) for a in V8 for b in V8),
                       (-1, 0, 1), "three outputs: a<b, a=b, a>b")
PLUS_ONE = answers_task("n_plus_one", 1, (((a,), a + 1) for a in range(7)), range(1, 8),
                        "the number after a (a = 0..6); one output node per answer 1..7")

# --------------------------------------------------- rung 3: arithmetic, single operator
V4 = range(4)
ADD_CHECK = yes_no("n_add_check", 3, (((a, b, c), a + b == c) for a in V4 for b in V4 for c in range(7)),
                   "is a + b = c, a,b in 0..3, c in 0..6")
ADD = answers_task("n_add", 2, (((a, b), a + b) for a in V4 for b in V4), range(7), "a + b, 7 answer nodes")
SUB = answers_task("n_sub", 2, (((a, b), a - b) for a in V4 for b in V4), range(-3, 4), "a - b, 7 answer nodes")
MUL = answers_task("n_mul", 2, (((a, b), a * b) for a in V4 for b in V4), range(10),
                   "a x b, answers 0..9, 10 answer nodes (5, 7 and 8 never occur, so those nodes are always False)")

# ---------------------------------------------- rung 4: the operator is in the question
OPS = {0: ("+", lambda x, y: x + y), 1: ("-", lambda x, y: x - y), 2: ("x", lambda x, y: x * y)}


def calc_items(ops, values):
    for a, o, b in product(values, ops, values):
        yield (a, o, b), OPS[o][1](a, b)


CALC_PM = answers_task("c_plus_minus", 3, calc_items((0, 1), V4), range(-3, 7),
                       "a op b with op in {+ (0), - (1)}; the middle input says which")
CALC_ALL = answers_task("c_all_ops", 3, calc_items((0, 1, 2), V4), range(-3, 10),
                        "a op b with op in {+, -, x}; held back as the test set: every x question with an operand equal to 3")
# held back for testing rules: every multiplication with an operand of 3 (7 of the 16 x-questions)
CALC_ALL_TEST_QUESTIONS = tuple(c for c in CALC_ALL.cases if c[0][1] == 2 and 3 in (c[0][0], c[0][2]))

# ---------------------------------------------------------------- rung 5: brackets
V3 = range(3)


def bracket_items():
    for a, o1, b, o2, c in product(V3, (0, 1, 2), V3, (0, 1, 2), V3):
        left = OPS[o2][1](OPS[o1][1](a, b), c)          # (a o1 b) o2 c
        right = OPS[o1][1](a, OPS[o2][1](b, c))         # a o1 (b o2 c)
        yield (a, o1, b, o2, c, 0), left               # last input 0: brackets on the left
        yield (a, o1, b, o2, c, 1), right              # last input 1: brackets on the right


_vals = sorted({v for _, v in bracket_items()})
BRACKETS = answers_task("e_brackets", 6, bracket_items(), _vals,
                        "inputs a, op1, b, op2, c, shape; shape 0 = (a op1 b) op2 c, shape 1 = a op1 (b op2 c); "
                        "a, b, c in 0..2")


# ------------------------------------------------------------- rung 6: fractions
def fraction_items():
    for p, q, r, s in product(range(5), range(1, 5), range(5), range(1, 5)):
        yield (p, q, r, s), p * s == r * q       # p/q == r/s without dividing


FRACTION_EQUAL = yes_no("f_equal", 4, fraction_items(), "is p/q equal to r/s; p, r in 0..4, q, s in 1..4")


def fraction_less_items():
    for p, q, r, s in product(range(5), range(1, 5), range(5), range(1, 5)):
        yield (p, q, r, s), p * s < r * q


FRACTION_LESS = yes_no("f_less", 4, fraction_less_items(), "is p/q smaller than r/s")

RUNGS = {
    "1 yes/no, 1 to 3 inputs (every function)": None,
    "2 whole numbers 0..7": [EQUAL, PLUS_ONE_CHECK, LESS, COMPARE, PLUS_ONE],
    "3 one operator": [ADD_CHECK, ADD, SUB, MUL],
    "4 operator in the question": [CALC_PM, CALC_ALL],
    "5 brackets": [BRACKETS],
    "6 fractions": [FRACTION_EQUAL, FRACTION_LESS],
}


def dump():
    out = {}
    for rung, ts in RUNGS.items():
        if ts is None:
            continue
        for t in ts:
            out[t.name] = {"note": t.note, "n_inputs": t.n_inputs, "n_outputs": t.n_outputs,
                           "questions": len(t.cases), "cases": [[list(i), [int(x) for x in o]] for i, o in t.cases]}
    (HERE / "ladder_v1_questions.json").write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    b = boolean_rungs()
    for n in (1, 2, 3):
        print(f"yes/no {n} inputs: {sum(len(v) for v in b[n].values())} functions in {len(b[n])} classes",
              {rep: len(m) for rep, m in b[n].items()} if n == 3 else "")
    dev = sum(len(b[3][r]) for r in DEVELOPMENT_CLASSES_3)
    test = sum(len(b[3][r]) for r in TEST_CLASSES_3)
    print("3-input development functions", dev, "test functions", test, "constants", len(b[3][0]))
    assert set(DEVELOPMENT_CLASSES_3 + TEST_CLASSES_3 + CONSTANT_CLASS_3) == set(b[3])
    out = dump()
    for k, v in out.items():
        pos = sum(1 for _, o in v["cases"] for x in o if x)
        print(f"{k:<18} inputs {v['n_inputs']} outputs {v['n_outputs']:>2} questions {v['questions']:>4}  ({v['note']})")
    print("held back questions in c_all_ops:", len(CALC_ALL_TEST_QUESTIONS))
