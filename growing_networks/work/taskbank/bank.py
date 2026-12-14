"""The task bank (20261213). One module: every task's complete question list, and which task builds on which.

Use:
    import bank
    bank.names()                     # every task name
    t = bank.get("add3")             # a Spec: .questions (list of (inputs, answer)), .edges, .skill ...
    bank.to_core_task("add3")        # (core Task, representation) usable with growing_networks/core/evaluator.py
    bank.arrays("add3")              # (x, y) numpy arrays: inputs coded, answers coded +1/-1 (one node per answer value)
    bank.builds_on("add3")           # names of the tasks it builds on

Words used here (the same as wiki/Formal definitions.md):
  question  one set of inputs with its right answer.
  task      a complete list of questions.   skill  a family of related tasks.
  "B builds on A" (an Edge): for every question q of B there is a question s(q) of A, and a rule g, such that
      B(q) = g(A(s(q)), r(q))        r(q) = the part of q that A does not use.
  Two other forms are recorded and checked the same way:
    kind "builds"   one or more parent tasks; g is a plain function of the parent answers and the question.
    kind "compose"  the finishing step g is itself a task of the bank (its name is in `finisher`), so the whole
                    is checked by looking g's question up in that task's list.
    kind "special"  g is the identity: B is a part of A (every question of B is a question of A with the same answer).
                    Recorded, but NOT counted as "builds on" in the totals.

Nothing here writes a file. Nothing in growing_networks/core is changed.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# --------------------------------------------------------------------------- data classes


@dataclass
class Edge:
    parents: list                     # names of the tasks built on
    s: list                           # one function per parent: question inputs of B -> question inputs of that parent
    g: Optional[Callable]             # g(parent_answers (tuple), q) -> answer of B   (None when `finisher` is used)
    g_text: str                       # the same rule in plain words
    kind: str = "builds"              # "builds" | "compose" | "special"
    finisher: Optional[str] = None    # name of a bank task that is g
    fin: Optional[Callable] = None    # fin(parent_answers, q) -> inputs of the finisher's question


@dataclass
class Spec:
    name: str
    skill: str
    fields: list                      # [(field name, lowest value, highest value)], booleans are 0..1
    rule: Callable                    # the answer, one way
    alt: Callable                     # the answer, a second, independent way
    doc: str                          # what it asks, in one plain sentence
    example: str                      # one worked question
    origin: str = "new"               # "stock" (the bank before round eleven) or "new"
    valid: Optional[Callable] = None  # keeps only some combinations of inputs
    boolean: bool = False             # answer is yes or no
    sense: str = "symbols"            # "symbols", "seeing", "hearing"
    edges: list = field(default_factory=list)
    questions: list = field(default_factory=list)
    answer_values: list = field(default_factory=list)
    lookup: dict = field(default_factory=dict)


REG: dict = {}
ORDER: list = []


def _add(name, skill, fields, rule, alt, doc, example, origin="new", valid=None, boolean=False,
         sense="symbols", edges=None):
    assert name not in REG, name
    sp = Spec(name, skill, fields, rule, alt, doc, example, origin, valid, boolean, sense, edges or [])
    qs = []
    for ins in product(*[range(lo, hi + 1) for _, lo, hi in fields]):
        if valid is None or valid(ins):
            ans = rule(ins)
            qs.append((ins, bool(ans) if boolean else ans))
    sp.questions = qs
    sp.lookup = {ins: ans for ins, ans in qs}
    vals = sorted({a for _, a in qs})
    sp.answer_values = [False, True] if boolean else vals
    REG[name] = sp
    ORDER.append(name)
    return sp


def E(parents, s, g, text, kind="builds", finisher=None, fin=None):
    if not isinstance(parents, (list, tuple)):
        parents, s = [parents], [s]
    return Edge(list(parents), list(s), g, text, kind, finisher, fin)


def bits(n, p="x"):
    return [(f"{p}{i + 1}", 0, 1) for i in range(n)]


def nums(names, lo, hi):
    return [(n, lo, hi) for n in names]


OPS = {0: lambda x, y: x + y, 1: lambda x, y: x - y, 2: lambda x, y: x * y}
OPN = {0: "plus", 1: "minus", 2: "times"}
SK_LOGIC, SK_CMP, SK_ARITH, SK_CALC = "Logic on true-or-false inputs", "Comparing small numbers", \
    "Arithmetic on small numbers", "The calculator"
SK_BR, SK_FR, SK_BALL = "Expressions with brackets", "Fractions", "The ball world"
SK_CNT, SK_LOG2, SK_LONG, SK_CHK = "Counting switches", "Logic on more inputs", "Longer arithmetic", \
    "Yes-or-no tests on arithmetic"
SK_ORD, SK_ON, SK_BR2, SK_MOT = "Ordering several numbers", "Counting on", "Other bracket shapes", "Rules of motion"
SK_GRID, SK_CLIP, SK_REM, SK_TAKE = "Grid pictures", "Clips of beeps", "Remainders", "Take-away games"

# =========================================================================== STOCK (before round eleven)
# --- logic (core ladder and the named three-input tasks)
_add("copy", SK_LOGIC, bits(1, "a"), lambda q: q[0], lambda q: bool(q[0]), "The answer is the input.",
     "input true -> true", "stock", boolean=True)
_add("not", SK_LOGIC, bits(1, "a"), lambda q: 1 - q[0], lambda q: not q[0], "The answer is the opposite of the input.",
     "input true -> false", "stock", boolean=True)
_add("and", SK_LOGIC, bits(2, "a"), lambda q: q[0] & q[1], lambda q: min(q) == 1, "True only if both inputs are true.",
     "true, false -> false", "stock", boolean=True)
_add("or", SK_LOGIC, bits(2, "a"), lambda q: q[0] | q[1], lambda q: max(q) == 1, "True if either input is true.",
     "true, false -> true", "stock", boolean=True)
_add("same", SK_LOGIC, bits(2, "a"), lambda q: q[0] == q[1], lambda q: (q[0] + q[1]) % 2 == 0,
     "True if the two inputs are equal.", "true, true -> true", "stock", boolean=True)
_add("different", SK_LOGIC, bits(2, "a"), lambda q: q[0] != q[1], lambda q: (q[0] + q[1]) % 2 == 1,
     "True if the two inputs differ.", "true, false -> true", "stock", boolean=True,
     edges=[E("same", lambda q: q, lambda a, q: not a[0], "answer 'same' on the two inputs, then say the opposite",
              kind="builds")])
_add("and_then_or", SK_LOGIC, bits(3, "a"), lambda q: (q[0] & q[1]) | q[2],
     lambda q: bool(q[2]) or (q[0] and q[1]), "(A and B) or C.", "true, true, false -> true", "stock", boolean=True,
     edges=[E("and", lambda q: q[:2], lambda a, q: a[0] or q[2], "do 'and' on A and B, then 'or' with C")])
_add("or_then_and", SK_LOGIC, bits(3, "a"), lambda q: (q[0] | q[1]) & q[2],
     lambda q: bool(q[2]) and (q[0] or q[1]), "(A or B) and C.", "true, false, true -> true", "stock", boolean=True,
     edges=[E("or", lambda q: q[:2], lambda a, q: a[0] and q[2], "do 'or' on A and B, then 'and' with C")])
_add("same_ab", SK_LOGIC, bits(3, "abc"), lambda q: q[0] == q[1], lambda q: q[0] ^ q[1] == 0,
     "Are a and b equal (c is ignored)?", "a=true, b=true, c=false -> true", "stock", boolean=True)
_add("same_bc", SK_LOGIC, bits(3, "abc"), lambda q: q[1] == q[2], lambda q: q[1] ^ q[2] == 0,
     "Are b and c equal (a is ignored)?", "a=false, b=true, c=false -> false", "stock", boolean=True)
_add("same_ac", SK_LOGIC, bits(3, "abc"), lambda q: q[0] == q[2], lambda q: q[0] ^ q[2] == 0,
     "Are a and c equal (b is ignored)?", "a=true, b=false, c=true -> true", "stock", boolean=True)
_add("parity3", SK_LOGIC, bits(3, "abc"), lambda q: sum(q) % 2 == 1, lambda q: (q[0] ^ q[1] ^ q[2]) == 1,
     "Is an odd number of a, b, c true?", "true, true, true -> true", "stock", boolean=True)
# --- comparing numbers 0..7
_V8 = [("a", 0, 7), ("b", 0, 7)]
_add("n_equal", SK_CMP, _V8, lambda q: q[0] == q[1], lambda q: abs(q[0] - q[1]) == 0,
     "Are the two numbers the same?", "3, 3 -> true", "stock", boolean=True)
_add("n_less", SK_CMP, _V8, lambda q: q[0] < q[1], lambda q: q[1] - q[0] > 0,
     "Is the first number smaller than the second?", "2, 5 -> true", "stock", boolean=True)
_add("n_plus_one_check", SK_CMP, _V8, lambda q: q[1] == q[0] + 1, lambda q: q[1] - q[0] == 1,
     "Is the second number exactly one more than the first?", "4, 5 -> true", "stock", boolean=True)
_add("n_compare", SK_CMP, _V8, lambda q: (q[0] > q[1]) - (q[0] < q[1]), lambda q: int(np.sign(q[0] - q[1])),
     "Which is bigger: -1 if the first is smaller, 0 if equal, +1 if the first is bigger.", "6, 2 -> +1", "stock")
_add("n_plus_one", SK_CMP, [("a", 0, 6)], lambda q: q[0] + 1, lambda q: sum([q[0], 1]),
     "What number comes after the input?", "4 -> 5", "stock")
_add("n_max", SK_CMP, _V8, lambda q: max(q), lambda q: sorted(q)[-1], "Which of the two numbers is bigger?",
     "3, 6 -> 6", "stock")
REG["n_less"].edges.append(E("n_compare", lambda q: q, lambda a, q: a[0] == -1, "say which is bigger, then ask whether the answer was 'the first is smaller'"))
REG["n_equal"].edges.append(E("n_compare", lambda q: q, lambda a, q: a[0] == 0, "say which is bigger, then ask whether the answer was 'neither'"))
# --- arithmetic one operator, numbers 0..3
_V4 = [("a", 0, 3), ("b", 0, 3)]
_add("n_add", SK_ARITH, _V4, lambda q: q[0] + q[1], lambda q: sum(q), "What is a + b?", "2, 3 -> 5", "stock")
_add("n_sub", SK_ARITH, _V4, lambda q: q[0] - q[1], lambda q: -(q[1] - q[0]), "What is a - b (it can be negative)?",
     "1, 3 -> -2", "stock")
_add("n_mul", SK_ARITH, _V4, lambda q: q[0] * q[1], lambda q: sum([q[0]] * q[1]), "What is a x b?", "3, 3 -> 9", "stock")
_add("n_add_check", SK_ARITH, [("a", 0, 3), ("b", 0, 3), ("c", 0, 6)], lambda q: q[0] + q[1] == q[2],
     lambda q: q[2] - q[0] == q[1], "Is a + b equal to c?", "2, 3, 5 -> true", "stock", boolean=True,
     edges=[E("n_add", lambda q: q[:2], lambda a, q: a[0] == q[2], "add a and b, then ask whether the result is c")])
# --- the calculator (the operator is one of the inputs: 0 plus, 1 minus, 2 times)
_add("c_plus_minus", SK_CALC, [("a", 0, 3), ("op", 0, 1), ("b", 0, 3)], lambda q: OPS[q[1]](q[0], q[2]),
     lambda q: q[0] + q[2] if q[1] == 0 else q[0] - q[2], "a op b with op plus or minus.", "3, minus, 1 -> 2", "stock")
_add("c_all_ops", SK_CALC, [("a", 0, 3), ("op", 0, 2), ("b", 0, 3)], lambda q: OPS[q[1]](q[0], q[2]),
     lambda q: [q[0] + q[2], q[0] - q[2], q[0] * q[2]][q[1]], "a op b with op plus, minus or times.",
     "3, times, 2 -> 6", "stock")
REG["c_plus_minus"].edges.append(E("c_all_ops", lambda q: q, lambda a, q: a[0],
                                   "every question is also a question of the full calculator", kind="special"))
# --- brackets (bridge rungs; operators 0 plus, 1 minus, 2 times)
_add("B1", SK_BR, [("a", 0, 2), ("o1", 0, 2), ("b", 0, 2)], lambda q: OPS[q[1]](q[0], q[2]),
     lambda q: [q[0] + q[2], q[0] - q[2], q[0] * q[2]][q[1]], "a op b.", "2, minus, 1 -> 1", "stock")
REG["B1"].edges.append(E("c_all_ops", lambda q: q, lambda a, q: a[0], "every question is also a calculator question",
                         kind="special"))
_b2 = lambda q: OPS[q[3]](OPS[q[1]](q[0], q[2]), q[4])
_add("B2", SK_BR, [("a", 0, 2), ("o1", 0, 2), ("b", 0, 2), ("o2", 0, 2), ("c", 0, 2)], _b2,
     lambda q: [x for x in [eval(f"({q[0]}{'+-*'[q[1]]}{q[2]}){'+-*'[q[3]]}{q[4]}")]][0],
     "(a op b) op c.", "(2 - 1) x 2 = 2", "stock",
     edges=[E("B1", lambda q: q[:3], lambda a, q: OPS[q[3]](a[0], q[4]), "work out a op b, then apply the second operator with c")])
_add("B3", SK_BR, [("a", 0, 2), ("o1", 0, 2), ("b", 0, 2), ("o2", 0, 2), ("c", 0, 2), ("shape", 0, 1)],
     lambda q: OPS[q[3]](OPS[q[1]](q[0], q[2]), q[4]) if q[5] == 0 else OPS[q[1]](q[0], OPS[q[3]](q[2], q[4])),
     lambda q: eval(f"({q[0]}{'+-*'[q[1]]}{q[2]}){'+-*'[q[3]]}{q[4]}") if q[5] == 0 else
     eval(f"{q[0]}{'+-*'[q[1]]}({q[2]}{'+-*'[q[3]]}{q[4]})"),
     "Either (a op b) op c or a op (b op c); the last input says which.", "2 - (1 x 2) = 0", "stock",
     edges=[E("B1", lambda q: q[:3] if q[5] == 0 else q[2:5],
              lambda a, q: OPS[q[3]](a[0], q[4]) if q[5] == 0 else OPS[q[1]](q[0], a[0]),
              "work out the inner pair the shape names, then finish with the other operator")])
_SH4 = {
    0: lambda a, o1, b, o2, c, o3, d: OPS[o3](OPS[o2](OPS[o1](a, b), c), d),
    1: lambda a, o1, b, o2, c, o3, d: OPS[o3](OPS[o1](a, OPS[o2](b, c)), d),
    2: lambda a, o1, b, o2, c, o3, d: OPS[o1](a, OPS[o3](OPS[o2](b, c), d)),
    3: lambda a, o1, b, o2, c, o3, d: OPS[o1](a, OPS[o2](b, OPS[o3](c, d))),
    4: lambda a, o1, b, o2, c, o3, d: OPS[o2](OPS[o1](a, b), OPS[o3](c, d)),
}
_V2 = lambda n: [(x, 0, 1) for x in n]
_add("B4", SK_BR, [("a", 0, 1), ("o1", 0, 2), ("b", 0, 1), ("o2", 0, 2), ("c", 0, 1), ("o3", 0, 2), ("d", 0, 1)],
     lambda q: _SH4[0](*q), lambda q: eval(f"(({q[0]}{'+-*'[q[1]]}{q[2]}){'+-*'[q[3]]}{q[4]}){'+-*'[q[5]]}{q[6]}"),
     "((a op b) op c) op d, four numbers from 0 and 1.", "((1 + 1) x 1) - 1 = 1", "stock",
     edges=[E("B2", lambda q: q[:5], lambda a, q: OPS[q[5]](a[0], q[6]), "do the three-term bracket first, then the last operator with d")])
_B5S = {
    0: "(({a}{o1}{b}){o2}{c}){o3}{d}", 1: "({a}{o1}({b}{o2}{c})){o3}{d}", 2: "{a}{o1}(({b}{o2}{c}){o3}{d})",
    3: "{a}{o1}({b}{o2}({c}{o3}{d}))", 4: "({a}{o1}{b}){o2}({c}{o3}{d})"}
_add("B5", SK_BR, [("a", 0, 1), ("o1", 0, 2), ("b", 0, 1), ("o2", 0, 2), ("c", 0, 1), ("o3", 0, 2), ("d", 0, 1),
                   ("shape", 0, 4)],
     lambda q: _SH4[q[7]](*q[:7]),
     lambda q: eval(_B5S[q[7]].format(a=q[0], b=q[2], c=q[4], d=q[6], o1="+-*"[q[1]], o2="+-*"[q[3]], o3="+-*"[q[5]])),
     "Four numbers, any of the five ways of putting in brackets (the last input says which).",
     "shape 4: (1 + 0) x (1 - 1) = 0", "stock",
     edges=[E("B1", lambda q: {0: q[0:3], 1: q[2:5], 2: q[2:5], 3: q[4:7], 4: q[0:3]}[q[7]],
              lambda a, q: {0: lambda: OPS[q[5]](OPS[q[3]](a[0], q[4]), q[6]),
                            1: lambda: OPS[q[5]](OPS[q[1]](q[0], a[0]), q[6]),
                            2: lambda: OPS[q[1]](q[0], OPS[q[5]](a[0], q[6])),
                            3: lambda: OPS[q[1]](q[0], OPS[q[3]](q[2], a[0])),
                            4: lambda: OPS[q[3]](a[0], OPS[q[5]](q[4], q[6]))}[q[7]](),
              "work out one inner pair, then do the rest of the expression around it")])
# --- fractions (p/q against r/s, p and r from 0 to 4, q and s from 1 to 4)
_FR = [("p", 0, 4), ("q", 1, 4), ("r", 0, 4), ("s", 1, 4)]
_add("f_equal", SK_FR, _FR, lambda q: q[0] * q[3] == q[2] * q[1],
     lambda q: abs(q[0] / q[1] - q[2] / q[3]) < 1e-12, "Is p/q equal to r/s?", "1/2 and 2/4 -> true", "stock", boolean=True)
_add("f_less", SK_FR, _FR, lambda q: q[0] * q[3] < q[2] * q[1], lambda q: q[0] / q[1] < q[2] / q[3] - 1e-12,
     "Is p/q smaller than r/s?", "1/3 and 1/2 -> true", "stock", boolean=True)
# --- the ball world, first rung only (the others are in the external list)
_add("P1", SK_BALL, [("pos", 0, 15), ("vel", -3, 3)], lambda q: q[0] + q[1], lambda q: sum(q),
     "Ball on a line of 16 positions moving at constant speed: where is it after one step?", "pos 5, speed -2 -> 3",
     "stock", valid=lambda q: 0 <= q[0] + q[1] <= 15)

# =========================================================================== NEW TASKS
# ---- Counting switches: six on/off switches. count_k = how many of the first k are on.
def _count_alt(q):
    return "".join(str(int(v)) for v in q).count("1")


_add("count2", SK_CNT, bits(2), lambda q: sum(q), _count_alt, "How many of two switches are on?", "on, on -> 2",
     edges=[E("copy", lambda q: q[:1], lambda a, q: a[0] + q[1], "read switch 1 (copy), then add switch 2")])
for _k in range(3, 7):
    _add(f"count{_k}", SK_CNT, bits(_k), lambda q: sum(q), _count_alt, f"How many of {_k} switches are on?",
         "on, off, on" + (", off" * (_k - 3)) + " -> 2",
         edges=[E(f"count{_k - 1}", lambda q: q[:-1], lambda a, q: a[0] + q[-1],
                  "count the first switches, then add the last one")])
_add("majority3", SK_CNT, bits(3), lambda q: sum(q) >= 2, lambda q: sorted(q)[1] == 1,
     "Are at least two of three switches on?", "on, on, off -> true", boolean=True,
     edges=[E("count3", lambda q: q, lambda a, q: a[0] >= 2, "count the switches, then ask whether the count is 2 or more")])
_add("majority5", SK_CNT, bits(5), lambda q: sum(q) >= 3, lambda q: 2 * sum(q) > 5,
     "Are at least three of five switches on?", "on, on, off, on, off -> true", boolean=True,
     edges=[E("count5", lambda q: q, lambda a, q: a[0] >= 3, "count, then ask whether the count is 3 or more")])
_add("half6", SK_CNT, bits(6), lambda q: sum(q) >= 3, lambda q: bin(int("".join(map(str, q)), 2)).count("1") >= 3,
     "Are at least half of six switches on?", "on, off, on, off, on, off -> true", boolean=True,
     edges=[E("count6", lambda q: q, lambda a, q: a[0] >= 3, "count, then ask whether the count is 3 or more")])
_add("exactly_two3", SK_CNT, bits(3), lambda q: sum(q) == 2,
     lambda q: (q[0] and q[1] and not q[2]) or (q[0] and q[2] and not q[1]) or (q[1] and q[2] and not q[0]),
     "Are exactly two of three switches on?", "on, off, on -> true", boolean=True,
     edges=[E("count3", lambda q: q, lambda a, q: a[0] == 2, "count, then ask whether the count is exactly 2")])


def _xor_all(q):
    r = 0
    for v in q:
        r ^= v
    return r == 1


_add("parity4", SK_CNT, bits(4), lambda q: sum(q) % 2 == 1, _xor_all, "Is an odd number of four switches on?",
     "on, on, on, off -> true", boolean=True,
     edges=[E("count4", lambda q: q, lambda a, q: a[0] % 2 == 1, "count, then ask whether the count is odd"),
            E("parity3", lambda q: q[:3], None, "is the parity of the first three different from the fourth switch?",
              kind="compose", finisher="different", fin=lambda a, q: (int(a[0]), q[3]))])
_add("parity6", SK_CNT, bits(6), lambda q: sum(q) % 2 == 1, _xor_all, "Is an odd number of six switches on?",
     "on, on, on, on, on, off -> true", boolean=True,
     edges=[E("count6", lambda q: q, lambda a, q: a[0] % 2 == 1, "count, then ask whether the count is odd")])
REG["parity3"].edges.append(E("count3", lambda q: q, lambda a, q: a[0] % 2 == 1, "count, then ask whether the count is odd"))
REG["parity3"].edges.append(E("different", lambda q: q[:2], None, "the first two inputs differ?  then 'different' with the third",
                              kind="compose", finisher="different", fin=lambda a, q: (int(a[0]), q[2])))

# ---- Logic on more inputs
_add("and3", SK_LOG2, bits(3), lambda q: all(q), lambda q: sum(q) == 3, "True only if all three inputs are true.",
     "true, true, false -> false", boolean=True,
     edges=[E("and", lambda q: q[:2], lambda a, q: a[0] and q[2], "'and' of the first two, then 'and' with the third")])
_add("or3", SK_LOG2, bits(3), lambda q: any(q), lambda q: sum(q) > 0, "True if any of the three inputs is true.",
     "false, false, true -> true", boolean=True,
     edges=[E("or", lambda q: q[:2], lambda a, q: a[0] or q[2], "'or' of the first two, then 'or' with the third")])
_add("and4", SK_LOG2, bits(4), lambda q: all(q), lambda q: sum(q) == 4, "True only if all four inputs are true.",
     "true, true, true, true -> true", boolean=True,
     edges=[E("and3", lambda q: q[:3], lambda a, q: a[0] and q[3], "'and' of the first three, then 'and' with the fourth")])
_add("or4", SK_LOG2, bits(4), lambda q: any(q), lambda q: sum(q) > 0, "True if any of the four inputs is true.",
     "false, false, false, false -> false", boolean=True,
     edges=[E("or3", lambda q: q[:3], lambda a, q: a[0] or q[3], "'or' of the first three, then 'or' with the fourth")])
_add("none3", SK_LOG2, bits(3), lambda q: not any(q), lambda q: sum(q) == 0, "True only if all three inputs are false.",
     "false, false, false -> true", boolean=True,
     edges=[E("or3", lambda q: q, lambda a, q: not a[0], "'or' of all three, then the opposite")])
_add("all_same3", SK_LOG2, bits(3), lambda q: q[0] == q[1] == q[2], lambda q: len(set(q)) == 1,
     "Are all three inputs equal?", "true, true, true -> true", boolean=True,
     edges=[E(["same_ab", "same_bc"], [lambda q: q, lambda q: q], None, "a equals b, and b equals c",
              kind="compose", finisher="and", fin=lambda a, q: (int(a[0]), int(a[1])))])

# ---- Longer arithmetic (numbers 0..3)
_V3 = [("a", 0, 3), ("b", 0, 3), ("c", 0, 3)]
_V4n = _V3 + [("d", 0, 3)]
_add("add3", SK_LONG, _V3, lambda q: q[0] + q[1] + q[2], lambda q: sum(sorted(q)), "What is a + b + c?", "1, 2, 3 -> 6",
     edges=[E("n_add", lambda q: q[:2], lambda a, q: a[0] + q[2], "add a and b, then add c")])
_add("add4", SK_LONG, _V4n, lambda q: sum(q), lambda q: ((q[0] + q[1]) + q[2]) + q[3], "What is a + b + c + d?",
     "3, 3, 3, 3 -> 12",
     edges=[E("add3", lambda q: q[:3], lambda a, q: a[0] + q[3], "add the first three, then add d")])
_add("sub3", SK_LONG, _V3, lambda q: q[0] - q[1] - q[2], lambda q: q[0] - (q[1] + q[2]), "What is a - b - c?",
     "3, 1, 3 -> -1", edges=[E("n_sub", lambda q: q[:2], lambda a, q: a[0] - q[2], "work out a - b, then take away c")])
_add("addsub", SK_LONG, _V3, lambda q: q[0] + q[1] - q[2], lambda q: q[0] - q[2] + q[1], "What is a + b - c?",
     "2, 3, 1 -> 4", edges=[E("n_add", lambda q: q[:2], lambda a, q: a[0] - q[2], "add a and b, then take away c")])
_add("abs_diff", SK_LONG, _V4, lambda q: abs(q[0] - q[1]), lambda q: max(q) - min(q),
     "How far apart are a and b (always zero or more)?", "1, 3 -> 2",
     edges=[E("n_sub", lambda q: q, lambda a, q: abs(a[0]), "work out a - b, then drop the minus sign")])
_add("mul3", SK_LONG, _V3, lambda q: q[0] * q[1] * q[2], lambda q: q[0] * (q[1] * q[2]), "What is a x b x c?",
     "2, 3, 3 -> 18", edges=[E("n_mul", lambda q: q[:2], lambda a, q: a[0] * q[2], "multiply a and b, then multiply by c")])
_add("mul_add", SK_LONG, _V3, lambda q: q[0] * q[1] + q[2], lambda q: sum([q[0]] * q[1]) + q[2],
     "What is a x b + c?", "3, 2, 1 -> 7",
     edges=[E("n_mul", lambda q: q[:2], lambda a, q: a[0] + q[2], "multiply a and b, then add c")])

# ---- Yes-or-no tests on arithmetic
_add("sub_check", SK_CHK, [("a", 0, 3), ("b", 0, 3), ("c", -3, 3)], lambda q: q[0] - q[1] == q[2],
     lambda q: q[2] + q[1] == q[0], "Is a - b equal to c?", "3, 1, 2 -> true", boolean=True,
     edges=[E("n_sub", lambda q: q[:2], lambda a, q: a[0] == q[2], "work out a - b, then ask whether it is c")])
_add("mul_check", SK_CHK, [("a", 0, 3), ("b", 0, 3), ("c", 0, 9)], lambda q: q[0] * q[1] == q[2],
     lambda q: q[2] in [q[0] * k for k in range(q[1] + 1)][-1:], "Is a x b equal to c?", "2, 3, 6 -> true", boolean=True,
     edges=[E("n_mul", lambda q: q[:2], lambda a, q: a[0] == q[2], "work out a x b, then ask whether it is c")])
_add("add3_check", SK_CHK, _V3 + [("d", 0, 9)], lambda q: q[0] + q[1] + q[2] == q[3],
     lambda q: q[3] - q[2] - q[1] == q[0], "Is a + b + c equal to d?", "1, 2, 3, 6 -> true", boolean=True,
     edges=[E("add3", lambda q: q[:3], lambda a, q: a[0] == q[3], "work out a + b + c, then ask whether it is d")])
_add("diff_at_least_2", SK_CHK, _V4, lambda q: q[0] - q[1] >= 2, lambda q: q[0] >= q[1] + 2,
     "Is a at least 2 more than b?", "3, 1 -> true", boolean=True,
     edges=[E("n_sub", lambda q: q, lambda a, q: a[0] >= 2, "work out a - b, then ask whether it is 2 or more")])
_add("within_one", SK_CHK, _V4, lambda q: abs(q[0] - q[1]) <= 1, lambda q: q[0] in (q[1] - 1, q[1], q[1] + 1),
     "Are a and b at most 1 apart?", "2, 3 -> true", boolean=True,
     edges=[E("abs_diff", lambda q: q, lambda a, q: a[0] <= 1, "work out how far apart they are, then ask whether it is 0 or 1")])

# ---- Ordering several numbers (0..3)
_add("max3", SK_ORD, _V3, lambda q: max(q), lambda q: sorted(q)[-1], "Which of three numbers is the biggest?",
     "1, 3, 2 -> 3", edges=[E("n_max", lambda q: q[:2], lambda a, q: max(a[0], q[2]), "biggest of a and b, then biggest of that and c")])
_add("max4", SK_ORD, _V4n, lambda q: max(q), lambda q: sorted(q)[-1], "Which of four numbers is the biggest?",
     "1, 0, 2, 2 -> 2", edges=[E("max3", lambda q: q[:3], lambda a, q: max(a[0], q[3]), "biggest of the first three, then biggest of that and d")])
_add("largest_is_first", SK_ORD, _V3, lambda q: q[0] >= q[1] and q[0] >= q[2], lambda q: q[0] == max(q),
     "Is a at least as big as both b and c?", "3, 1, 2 -> true", boolean=True,
     edges=[E("max3", lambda q: q, lambda a, q: a[0] == q[0], "find the biggest of the three, then ask whether it equals a")])
_add("between", SK_ORD, _V3, lambda q: q[0] < q[1] < q[2], lambda q: list(q) == sorted(set(q)),
     "Is a smaller than b and b smaller than c?", "0, 2, 3 -> true", boolean=True,
     edges=[E(["n_less", "n_less"], [lambda q: (q[0], q[1]), lambda q: (q[1], q[2])], None, "(a < b) and (b < c)",
              kind="compose", finisher="and", fin=lambda a, q: (int(a[0]), int(a[1])))])
_add("equal3", SK_ORD, _V3, lambda q: q[0] == q[1] == q[2], lambda q: len(set(q)) == 1, "Are the three numbers all the same?",
     "2, 2, 2 -> true", boolean=True,
     edges=[E(["n_equal", "n_equal"], [lambda q: (q[0], q[1]), lambda q: (q[1], q[2])], None, "(a = b) and (b = c)",
              kind="compose", finisher="and", fin=lambda a, q: (int(a[0]), int(a[1])))])
_add("rank_of_first", SK_ORD, _V3, lambda q: (q[1] < q[0]) + (q[2] < q[0]), lambda q: len([v for v in q if v < q[0]]),
     "How many of b and c are smaller than a?", "2, 0, 3 -> 1",
     edges=[E(["n_less", "n_less"], [lambda q: (q[1], q[0]), lambda q: (q[2], q[0])], None,
              "(b < a) and (c < a), added up", kind="compose", finisher="count2", fin=lambda a, q: (int(a[0]), int(a[1])))])

# ---- Counting on
_add("plus_two", SK_ON, [("a", 0, 5)], lambda q: q[0] + 2, lambda q: q[0] + 1 + 1, "What number is two after the input?", "3 -> 5",
     edges=[E("n_plus_one", lambda q: q, None, "the number after the number after a", kind="compose",
              finisher="n_plus_one", fin=lambda a, q: (a[0],))])
_add("plus_three", SK_ON, [("a", 0, 4)], lambda q: q[0] + 3, lambda q: q[0] + 2 + 1, "What number is three after the input?", "3 -> 6",
     edges=[E("plus_two", lambda q: q, None, "two after a, then one more", kind="compose",
              finisher="n_plus_one", fin=lambda a, q: (a[0],))])
_add("plus_four", SK_ON, [("a", 0, 3)], lambda q: q[0] + 4, lambda q: q[0] + 3 + 1, "What number is four after the input?", "3 -> 7",
     edges=[E("plus_three", lambda q: q, None, "three after a, then one more", kind="compose",
              finisher="n_plus_one", fin=lambda a, q: (a[0],))])
_add("minus_one", SK_ON, [("a", 1, 7)], lambda q: q[0] - 1, lambda q: q[0] + (-1), "What number comes just before the input?", "5 -> 4")
_add("minus_two", SK_ON, [("a", 2, 7)], lambda q: q[0] - 2, lambda q: q[0] - 1 - 1, "What number is two before the input?", "5 -> 3",
     edges=[E("minus_one", lambda q: q, None, "the number before the number before a", kind="compose",
              finisher="minus_one", fin=lambda a, q: (a[0],))])

# ---- Other bracket shapes
_add("right3", SK_BR2, [("a", 0, 2), ("o1", 0, 2), ("b", 0, 2), ("o2", 0, 2), ("c", 0, 2)],
     lambda q: OPS[q[1]](q[0], OPS[q[3]](q[2], q[4])), lambda q: eval(f"{q[0]}{'+-*'[q[1]]}({q[2]}{'+-*'[q[3]]}{q[4]})"),
     "a op (b op c): the brackets are on the right.", "2 - (1 x 2) = 0",
     edges=[E("B1", lambda q: q[2:5], lambda a, q: OPS[q[1]](q[0], a[0]), "work out b op c first, then apply the first operator with a")])
_add("right4", SK_BR2, [("a", 0, 1), ("o1", 0, 2), ("b", 0, 1), ("o2", 0, 2), ("c", 0, 1), ("o3", 0, 2), ("d", 0, 1)],
     lambda q: _SH4[3](*q), lambda q: eval(f"{q[0]}{'+-*'[q[1]]}({q[2]}{'+-*'[q[3]]}({q[4]}{'+-*'[q[5]]}{q[6]}))"),
     "a op (b op (c op d)): brackets nested to the right, numbers 0 and 1.", "1 + (0 x (1 - 1)) = 1",
     edges=[E("right3", lambda q: q[2:7], lambda a, q: OPS[q[1]](q[0], a[0]), "work out the right-hand three-term bracket, then apply the first operator with a")])
_add("mid4", SK_BR2, [("a", 0, 1), ("o1", 0, 2), ("b", 0, 1), ("o2", 0, 2), ("c", 0, 1), ("o3", 0, 2), ("d", 0, 1)],
     lambda q: _SH4[4](*q), lambda q: eval(f"({q[0]}{'+-*'[q[1]]}{q[2]}){'+-*'[q[3]]}({q[4]}{'+-*'[q[5]]}{q[6]})"),
     "(a op b) op (c op d): two pairs, then the two answers joined.", "(1 + 1) x (0 + 1) = 2",
     edges=[E(["B1", "B1"], [lambda q: q[0:3], lambda q: q[4:7]], lambda a, q: OPS[q[3]](a[0], a[1]),
              "work out each pair, then apply the middle operator to the two answers")])
_add("precedence3", SK_BR2, [("a", 0, 2), ("o1", 0, 2), ("b", 0, 2), ("o2", 0, 2), ("c", 0, 2)],
     lambda q: (OPS[q[1]](q[0], OPS[q[3]](q[2], q[4])) if (q[3] == 2 and q[1] != 2) else OPS[q[3]](OPS[q[1]](q[0], q[2]), q[4])),
     lambda q: eval(f"{q[0]}{'+-*'[q[1]]}{q[2]}{'+-*'[q[3]]}{q[4]}"),
     "a op b op c with no brackets: times is done before plus and minus, otherwise left to right.", "2 + 1 x 2 = 4",
     edges=[E("B3", lambda q: q + (1 if (q[3] == 2 and q[1] != 2) else 0,), lambda a, q: a[0],
              "the answer is the bracketed question of B3 whose shape follows the precedence rule", kind="special")])

# ---- Rules of motion (ball on a line of 16 positions, speed -3 to 3, push -1, 0 or 1)
_add("push_speed", SK_MOT, [("vel", -3, 3), ("push", -1, 1)], lambda q: max(-3, min(3, q[0] + q[1])),
     lambda q: sorted([-3, q[0] + q[1], 3])[1], "Speed after a push (the speed never goes past 3 either way).", "speed 3, push +1 -> 3")
_add("next_pos_pushed", SK_MOT, [("pos", 0, 15), ("vel", -3, 3), ("push", -1, 1)],
     lambda q: q[0] + max(-3, min(3, q[1] + q[2])), lambda q: q[0] + sorted([-3, q[1] + q[2], 3])[1],
     "Where is the ball after one step with a push first (walls not reached)?", "pos 5, speed 1, push +1 -> 7",
     valid=lambda q: 0 <= q[0] + max(-3, min(3, q[1] + q[2])) <= 15,
     edges=[E("push_speed", lambda q: (q[1], q[2]), lambda a, q: q[0] + a[0], "work out the new speed, then add it to the position")])
_add("two_steps", SK_MOT, [("pos", 0, 15), ("vel", -3, 3)], lambda q: q[0] + 2 * q[1], lambda q: sum([q[0], q[1], q[1]]),
     "Where is the ball after two steps at constant speed (walls not reached)?", "pos 4, speed 3 -> 10",
     valid=lambda q: 0 <= q[0] + q[1] <= 15 and 0 <= q[0] + 2 * q[1] <= 15,
     edges=[E("P1", lambda q: q, None, "one step (P1), then one more step at the same speed", kind="compose",
              finisher="P1", fin=lambda a, q: (a[0], q[1]))])
_add("three_steps", SK_MOT, [("pos", 0, 15), ("vel", -3, 3)], lambda q: q[0] + 3 * q[1], lambda q: q[0] + q[1] + q[1] + q[1],
     "Where is the ball after three steps at constant speed (walls not reached)?", "pos 2, speed 3 -> 11",
     valid=lambda q: all(0 <= q[0] + k * q[1] <= 15 for k in (1, 2, 3)),
     edges=[E("two_steps", lambda q: q, None, "two steps, then one more step at the same speed", kind="compose",
              finisher="P1", fin=lambda a, q: (a[0], q[1]))])
_add("will_leave", SK_MOT, [("pos", 0, 15), ("vel", -3, 3)], lambda q: not (0 <= q[0] + q[1] <= 15),
     lambda q: q[0] + q[1] < 0 or q[0] + q[1] > 15, "Would the next step take the ball off the line?", "pos 14, speed 3 -> true",
     boolean=True)

# ---- Grid pictures (a 3 x 3 grid, nine cells, each lit or dark: rows are cells 1-3, 4-6, 7-9)
_G = bits(9, "p")
_ROWS = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
_COLS = [(0, 3, 6), (1, 4, 7), (2, 5, 8)]
_add("grid_lit", SK_GRID, _G, lambda q: sum(q), _count_alt, "How many cells of the 3 x 3 grid are lit?", "five lit -> 5", sense="seeing")
_rows_full = lambda q: sum(all(q[i] for i in r) for r in _ROWS)
_cols_full = lambda q: sum(all(q[i] for i in c) for c in _COLS)
_add("full_rows", SK_GRID, _G, _rows_full, lambda q: sum(1 for r in range(3) if q[3 * r:3 * r + 3] == (1, 1, 1)),
     "How many rows of the grid are lit all the way across?", "top row lit -> 1", sense="seeing",
     edges=[E(["and3"] * 3, [lambda q, r=r: tuple(q[i] for i in _ROWS[r]) for r in range(3)], None,
              "is each row all lit; then count the full rows", kind="compose", finisher="count3",
              fin=lambda a, q: tuple(int(v) for v in a))])
_add("full_cols", SK_GRID, _G, _cols_full, lambda q: sum(1 for c in range(3) if q[c] and q[c + 3] and q[c + 6]),
     "How many columns of the grid are lit all the way down?", "left column lit -> 1", sense="seeing",
     edges=[E(["and3"] * 3, [lambda q, c=c: tuple(q[i] for i in _COLS[c]) for c in range(3)], None,
              "is each column all lit; then count the full columns", kind="compose", finisher="count3",
              fin=lambda a, q: tuple(int(v) for v in a))])
_add("any_row_full", SK_GRID, _G, lambda q: _rows_full(q) >= 1, lambda q: any(q[3 * r:3 * r + 3] == (1, 1, 1) for r in range(3)),
     "Is at least one row lit all the way across?", "top row lit -> true", sense="seeing", boolean=True,
     edges=[E("full_rows", lambda q: q, lambda a, q: a[0] >= 1, "count the full rows, then ask whether there is one or more")])
_add("has_line", SK_GRID, _G, lambda q: _rows_full(q) + _cols_full(q) >= 1,
     lambda q: any(q[i] and q[i + 1] and q[i + 2] for i in (0, 3, 6)) or any(q[i] and q[i + 3] and q[i + 6] for i in (0, 1, 2)),
     "Is any row or any column lit all the way?", "middle column lit -> true", sense="seeing", boolean=True,
     edges=[E(["full_rows", "full_cols"], [lambda q: q, lambda q: q], lambda a, q: a[0] + a[1] >= 1,
              "count the full rows and the full columns, then ask whether there is at least one in all")])
_add("mirror_lr", SK_GRID, _G, lambda q: q[0] == q[2] and q[3] == q[5] and q[6] == q[8],
     lambda q: all(q[3 * r] == q[3 * r + 2] for r in range(3)),
     "Is the left column the same as the right column?", "left and right both lit -> true", sense="seeing", boolean=True,
     edges=[E(["same"] * 3, [lambda q, r=r: (q[3 * r], q[3 * r + 2]) for r in range(3)], None,
              "does each row match across; then are all three rows matching", kind="compose", finisher="and3",
              fin=lambda a, q: tuple(int(v) for v in a))])
_STRIPS = bits(6, "p")
_add("lit_less", SK_GRID, _STRIPS, lambda q: sum(q[:3]) < sum(q[3:]), lambda q: _count_alt(q[:3]) < _count_alt(q[3:]),
     "Two strips of three cells: does the left strip have fewer lit cells than the right?", "one lit, then two lit -> true",
     sense="seeing", boolean=True,
     edges=[E(["count3", "count3"], [lambda q: q[:3], lambda q: q[3:]], None, "count the lit cells in each strip, then compare the counts",
              kind="compose", finisher="n_less", fin=lambda a, q: (a[0], a[1]))])
_add("lit_diff", SK_GRID, _STRIPS, lambda q: sum(q[:3]) - sum(q[3:]), lambda q: _count_alt(q[:3]) - _count_alt(q[3:]),
     "Two strips of three cells: how many more cells are lit on the left than on the right (negative if fewer)?",
     "three lit, then one lit -> 2", sense="seeing",
     edges=[E(["count3", "count3"], [lambda q: q[:3], lambda q: q[3:]], None, "count the lit cells in each strip, then take the right count from the left",
              kind="compose", finisher="n_sub", fin=lambda a, q: (a[0], a[1]))])

# ---- Clips of beeps (8 time slots, each beep or silence; a beep is a run of 1s)
_CL4, _CL8 = bits(4, "t"), bits(8, "t")
_runs = lambda q: len(re.findall("1+", "".join(str(int(v)) for v in q)))
_runs_alt = lambda q: sum(1 for i, v in enumerate(q) if v and (i == 0 or not q[i - 1]))
_add("beep_count4", SK_CLIP, _CL4, _runs_alt, _runs, "How many separate beeps are in a clip of four time slots?",
     "beep, silence, beep, beep -> 2", sense="hearing")
_add("beep_count8", SK_CLIP, _CL8, _runs_alt, _runs, "How many separate beeps are in a clip of eight time slots?",
     "beep, beep, silence, beep, silence, silence, beep, silence -> 3", sense="hearing",
     edges=[E(["beep_count4", "beep_count4"], [lambda q: q[:4], lambda q: q[4:]],
              lambda a, q: a[0] + a[1] - (1 if (q[3] and q[4]) else 0),
              "count the beeps in each half and add them, minus one if a beep runs across the middle")])
_add("first_beep_slot", SK_CLIP, _CL8, lambda q: next((i for i, v in enumerate(q) if v), 8),
     lambda q: ("".join(str(int(v)) for v in q) + "1").index("1"),
     "In which time slot (0 to 7) does the first beep start (8 if there is none)?", "silence, silence, beep -> 2", sense="hearing")
_add("echo", SK_CLIP, _CL8, lambda q: q[:4] == q[4:], lambda q: all(q[i] == q[i + 4] for i in range(4)),
     "Is the second half of the clip the same as the first half?", "beep, silence, beep, beep, then the same -> true",
     sense="hearing", boolean=True,
     edges=[E(["same"] * 4, [lambda q, i=i: (q[i], q[i + 4]) for i in range(4)], None, "does each slot match its partner; then do all four match",
              kind="compose", finisher="and4", fin=lambda a, q: tuple(int(v) for v in a))])
_add("faster_clip", SK_CLIP, _CL8, lambda q: (_runs_alt(q[:4]) > _runs_alt(q[4:])) - (_runs_alt(q[:4]) < _runs_alt(q[4:])),
     lambda q: int(np.sign(_runs(q[:4]) - _runs(q[4:]))),
     "Two clips of four slots: which has more beeps (-1 the second, 0 equal, +1 the first)?", "two beeps, then one -> +1",
     sense="hearing",
     edges=[E(["beep_count4", "beep_count4"], [lambda q: q[:4], lambda q: q[4:]], None,
              "count the beeps in each clip, then compare the counts", kind="compose", finisher="n_compare",
              fin=lambda a, q: (a[0], a[1]))])
_add("beep_sum", SK_CLIP, _CL8, lambda q: _runs_alt(q[:4]) + _runs_alt(q[4:]), lambda q: _runs(q[:4]) + _runs(q[4:]),
     "Two clips of four slots: how many beeps in all?", "two beeps, then one -> 3", sense="hearing",
     edges=[E(["beep_count4", "beep_count4"], [lambda q: q[:4], lambda q: q[4:]], None,
              "count the beeps in each clip, then add the counts", kind="compose", finisher="n_add",
              fin=lambda a, q: (a[0], a[1]))])

# ---- Remainders and take-away games (a pile of stones; each turn take 1 to k; whoever takes the last stone wins)
_add("rem3", SK_REM, [("a", 0, 12)], lambda q: q[0] % 3, lambda q: q[0] - 3 * (q[0] // 3),
     "What is left when the number is divided by 3?", "11 -> 2")
_add("rem4", SK_REM, [("a", 0, 12)], lambda q: q[0] % 4, lambda q: q[0] - 4 * (q[0] // 4),
     "What is left when the number is divided by 4?", "11 -> 3")


def _solve(pile, k, memo=None):
    """Brute force: best number of stones to take (0 if every move loses), by searching every continuation."""
    memo = {} if memo is None else memo

    def wins(p):
        if p not in memo:
            memo[p] = any(m <= p and (p - m == 0 or not wins(p - m)) for m in range(1, k + 1))
        return memo[p]

    for m in range(1, min(k, pile) + 1):
        if pile - m == 0 or not wins(pile - m):
            return m
    return 0


def _solve_misere(pile):
    """Brute force for the game where taking the last stone loses; best number to take (0 if every move loses)."""
    memo = {}

    def wins(p):
        if p not in memo:
            memo[p] = any(p - m > 0 and not wins(p - m) for m in (1, 2) if m <= p)
        return memo[p]

    for m in (1, 2):
        if m <= pile and pile - m > 0 and not wins(pile - m):
            return m
    return 0


_add("stones_move2", SK_TAKE, [("pile", 1, 12)], lambda q: [0, 1, 2][q[0] % 3], lambda q: _solve(q[0], 2),
     "Pile of 1 to 12 stones, take 1 or 2 each turn: how many should you take to win (0 if you cannot win)?", "pile 8 -> 2",
     edges=[E("rem3", lambda q: q, lambda a, q: [0, 1, 2][a[0]], "leave a multiple of 3: the move is the remainder after dividing by 3 (the same number)", kind="special")])
_add("stones_move3", SK_TAKE, [("pile", 1, 12)], lambda q: [0, 1, 2, 3][q[0] % 4], lambda q: _solve(q[0], 3),
     "Pile of 1 to 12 stones, take 1, 2 or 3 each turn: how many should you take to win (0 if you cannot win)?", "pile 7 -> 3",
     edges=[E("rem4", lambda q: q, lambda a, q: [0, 1, 2, 3][a[0]], "leave a multiple of 4: the move is the remainder after dividing by 4 (the same number)", kind="special")])
_add("stones_win2", SK_TAKE, [("pile", 1, 12)], lambda q: q[0] % 3 != 0, lambda q: _solve(q[0], 2) > 0,
     "Pile of 1 to 12 stones, take 1 or 2: can the player to move win?", "pile 9 -> false", boolean=True,
     edges=[E("stones_move2", lambda q: q, lambda a, q: a[0] != 0, "find the winning move; the player can win if there is one"),
            E("rem3", lambda q: q, lambda a, q: a[0] != 0, "the player can win unless the pile is a multiple of 3 (remainder 0)")])
_add("stones_misere2", SK_TAKE, [("pile", 1, 12)], lambda q: 0 if q[0] % 3 == 1 else (q[0] - 1) % 3, lambda q: _solve_misere(q[0]),
     "Pile of 1 to 12 stones, take 1 or 2 each turn, and whoever takes the LAST stone LOSES: how many should you take to win (0 if you cannot win)?",
     "pile 8 -> 1",
     edges=[E("rem3", lambda q: q, lambda a, q: 0 if a[0] == 1 else (a[0] - 1) % 3, "leave a pile that is one more than a multiple of 3: move = (remainder - 1) wrapped, or 0 when the remainder is 1")])

# --------------------------------------------------------------------------- stock tasks held outside this module
# Not regenerated here (they are pictures, sounds, games or other agents' code); recorded so the map is complete.
EXTERNAL = [
    # (name, skill, questions or size, where it lives, what it asks, builds on (declared, not checked here))
    ("stones_game", "The stones game", "12 starting piles (plays several moves)", "growing_networks/work/transfer, Tasks and skills section 7",
     "Win the take-1-or-2 stones game from every pile.", ["stones_move2"]),
    ("tic_tac_toe", "Board games", "4,520 positions", "Tasks and skills section 8", "Play 3-by-3 three-in-a-row.", []),
    ("drop_three", "Board games", "23,930 positions", "Tasks and skills section 8", "Play 4-by-4 drop-three.", ["tic_tac_toe"]),
    ("connect_four", "Board games", "scored against solvers", "Tasks and skills section 8", "Play Connect Four.", ["drop_three"]),
    ("P2", "The ball world", "112 states", "swarm/agents/world/world_definition.md", "Where is the ball next, with bounces?", ["P1"]),
    ("P3", "The ball world", "336 questions", "swarm/agents/world/world_definition.md", "The same, with a push first.", ["P2", "push_speed"]),
    ("P4", "The ball world", "P3 applied 1 to 8 times", "swarm/agents/world/world_definition.md", "Where is the ball after k pushes?", ["P3"]),
    ("C1", "The ball world", "111 starts", "swarm/agents/world/world_definition.md", "Choose pushes to reach a target and stop.", ["P3"]),
    ("C2", "The ball world", "111 starts", "swarm/agents/world/world_definition.md", "Reach the target at speed +2.", ["C1"]),
    ("C3", "The ball world", "104 starts", "swarm/agents/world/world_definition.md", "Reach the target avoiding a position.", ["C1"]),
    ("C4", "The ball world", "111 starts", "swarm/agents/world/world_definition.md", "Reach a different target.", ["C1"]),
    ("light_or_dark", "Seeing", "pictures made by code", "growing_networks/work/perception", "Is the picture light or dark?", []),
    ("contrast", "Seeing", "pictures made by code", "growing_networks/work/perception", "High or low contrast?", []),
    ("edge_direction", "Seeing", "pictures made by code", "growing_networks/work/perception", "Which way does the edge run?", []),
    ("shape", "Seeing", "pictures made by code", "growing_networks/work/perception", "Which of four shapes?", []),
    ("colour", "Seeing", "pictures made by code", "growing_networks/work/perception", "Which of four colours?", []),
    ("count_lines", "Seeing", "pictures of 1 to 7 lines", "growing_networks/work/perception (finding K6)", "How many lines?", []),
    ("more_lines", "Seeing", "pairs of pictures", "finding K6", "Which picture has more lines? (joins n_less)", ["count_lines", "n_less"]),
    ("equal_lines", "Seeing", "pairs of pictures", "finding K6", "Do the pictures have equal numbers of lines? (joins n_equal)", ["count_lines", "n_equal"]),
    ("sum_lines", "Seeing", "pairs of pictures", "finding K6", "How many lines in all? (joins n_add)", ["count_lines", "n_add"]),
    ("shape_and_colour", "Seeing", "one object, 4 shapes x 4 colours", "finding L3", "Name the shape and the colour.", ["shape", "colour"]),
    ("high_or_low", "Hearing", "clips made by code", "growing_networks/work/hearing", "Is the tone high or low?", []),
    ("rising_or_falling", "Hearing", "clips made by code", "growing_networks/work/hearing", "Does the pitch rise or fall?", []),
    ("sound_or_silence", "Hearing", "clips made by code", "growing_networks/work/hearing", "Is there any sound?", []),
    ("loud_or_soft", "Hearing", "clips made by code", "growing_networks/work/hearing", "Loud or soft?", []),
    ("one_or_two_tones", "Hearing", "clips made by code", "growing_networks/work/hearing", "One tone or two?", []),
    ("count_beeps", "Hearing", "clips of 1 to 7 beeps", "finding M3", "How many beeps?", []),
    ("faster_clip_real", "Hearing", "pairs of clips", "finding M3", "Which clip is faster? (joins n_less)", ["count_beeps", "n_less"]),
    ("pointer", "Selection", "k items and a pointer", "growing_networks/work/pointer", "Give the item the pointer names.", []),
]
EXTERNAL_SKILLS = {"The stones game", "Board games", "The ball world", "Seeing", "Hearing", "Selection"}

# --------------------------------------------------------------------------- access


def names(origin=None):
    return [n for n in ORDER if origin is None or REG[n].origin == origin]


def get(name):
    return REG[name]


def skills(origin=None):
    out = {}
    for n in names(origin):
        out.setdefault(REG[n].skill, []).append(n)
    return out


def builds_on(name, counted=True):
    """Names of the tasks `name` builds on. counted=False also returns the 'special' (identity) relations."""
    out = []
    for e in REG[name].edges:
        if counted and e.kind == "special":
            continue
        for p in e.parents + ([e.finisher] if e.finisher else []):
            if p not in out and p != name:
                out.append(p)
    return out


def edge_check(name):
    """Check every edge of one task: returns a list of problems (empty = every question passes)."""
    sp, problems = REG[name], []
    for e in sp.edges:
        for ins, ans in sp.questions:
            try:
                pa = tuple(REG[p].lookup[f(ins)] for p, f in zip(e.parents, e.s))
            except KeyError:
                problems.append((name, e.parents, ins, "s(q) is not a question of the parent"))
                break
            if e.finisher:
                fq = e.fin(pa, ins)
                if fq not in REG[e.finisher].lookup:
                    problems.append((name, e.finisher, ins, "finisher question missing"))
                    break
                got = REG[e.finisher].lookup[fq]
            else:
                got = e.g(pa, ins)
            if bool(got) != bool(ans) if sp.boolean else got != ans:
                problems.append((name, e.parents, ins, f"g gave {got}, answer is {ans}"))
                break
    return problems


# --------------------------------------------------------------------------- coding for learners
class BankRep:
    """Quacks like growing_networks.core.representations.Representation (inputs, targets, read, key, output_squash).

    Inputs: a yes/no input is one node (+1 / -1). A whole-number input with values lo..hi is, by default, the
    'ordered' code of findings L3 and N5: hi-lo nodes, node i is +1 when the value is above lo+i, else -1.
    input_code="onehot" gives one node per value instead.
    Answers: a yes/no answer is one node (+1 / -1). A whole-number answer is one node per possible answer value
    (+1 on the right one), read by the sign of every node, as in the existing ladder tasks.
    """
    output_squash = "tanh"
    version = "0.1"

    def __init__(self, spec, input_code="ordered"):
        self.spec, self.input_code = spec, input_code
        self.name = f"bank_{input_code}"

    @property
    def key(self):
        return f"{self.name}@{self.version}"

    def _enc_in(self, v, lo, hi):
        if hi == lo + 1 and lo == 0 and self.spec_bool_field(lo, hi):
            return [1.0 if v else -1.0]
        if self.input_code == "ordered":
            return [1.0 if v > lo + i else -1.0 for i in range(hi - lo)]
        return [1.0 if v == lo + i else -1.0 for i in range(hi - lo + 1)]

    @staticmethod
    def spec_bool_field(lo, hi):
        return (lo, hi) == (0, 1)

    def inputs(self, task=None):
        rows = []
        for ins, _ in self.spec.questions:
            r = []
            for v, (_, lo, hi) in zip(ins, self.spec.fields):
                r += self._enc_in(v, lo, hi)
            rows.append(r)
        return np.array(rows, float)

    def targets(self, task=None):
        sp = self.spec
        if sp.boolean:
            return np.array([[1.0 if a else -1.0] for _, a in sp.questions])
        return np.array([[1.0 if a == v else -1.0 for v in sp.answer_values] for _, a in sp.questions])

    def read(self, outputs):
        sp = self.spec
        out = np.asarray(outputs)
        if sp.boolean:
            return [(bool(x[0] > 0),) for x in out]
        return [tuple(bool(v > 0) for v in x) for x in out]

    @property
    def n_in(self):
        return self.inputs().shape[1]


def arrays(name, input_code="ordered"):
    rep = BankRep(REG[name], input_code)
    return rep.inputs(), rep.targets()


def to_core_task(name, input_code="ordered"):
    """(Task, representation) ready for growing_networks/core/evaluator.score(net, task, rep)."""
    from growing_networks.core.tasks import Task
    sp = REG[name]
    rep = BankRep(sp, input_code)
    if sp.boolean:
        cases = tuple((ins, (bool(a),)) for ins, a in sp.questions)
        n_out = 1
    else:
        cases = tuple((ins, tuple(a == v for v in sp.answer_values)) for ins, a in sp.questions)
        n_out = len(sp.answer_values)
    return Task(f"bank_{name}", len(sp.fields), n_out, cases, note=sp.doc), rep


if __name__ == "__main__":
    for o in ("stock", "new"):
        ns = names(o)
        print(o, len(ns), "tasks in", len(skills(o)), "skills (regenerated here)")
