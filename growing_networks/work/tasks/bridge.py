"""The bridge from one operator to brackets (ladder v2, rungs B1 to B5). Own folder.

Every question is listed. Every rung uses the same input layout and the same answer nodes,
so ONE network can be taught the rungs one after another:

  inputs (25 nodes, one node per value): a(3) op1(3) b(3) op2(3) c(3) shape(5) op3(3) d(2)
     a, b, c take 0..2 on the one- to three-term rungs; a, b, c, d take 0..1 on the four-term rungs
     ops: 0 = plus, 1 = minus, 2 = times
  answer nodes: one per value from MIN to MAX, true exactly for the answer.

Rungs (what is new at each step):
  B1 two_terms     a op1 b                                a, b in 0..2            27 questions
  B2 three_left    (a op1 b) op2 c                        a, b, c in 0..2        243
  B3 three_both    (a op1 b) op2 c  or  a op1 (b op2 c)   the shape node says which  486
  B4 four_left     ((a op1 b) op2 c) op3 d                values in 0..1         432
  B5 four_any      all five bracketings of four terms     values in 0..1        2160
The shape group (5 nodes, one per shape): three terms: 0 = (ab)c, 1 = a(bc). Four terms:
0 = ((ab)c)d, 1 = (a(bc))d, 2 = a((bc)d), 3 = a(b(cd)), 4 = (ab)(cd).

Held back for testing rules (never used to train, always asked afterwards):
  * T_times: every question whose operators are all 'times'  (the network never sees two times in one expression)
  * T_scatter: 10% of the remaining questions, picked by a fixed random draw (seed 7).
Mastery in these experiments means every NON-held-back question right; the held-back ones are scored
separately, so 'does a rule carry beyond what it was shown' is a number.
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from common import *  # noqa: E402,F401,F403
from growing_networks.core.tasks import Task  # noqa: E402

OPS = {0: lambda x, y: x + y, 1: lambda x, y: x - y, 2: lambda x, y: x * y}
GROUPS = [("a", 3), ("op1", 3), ("b", 3), ("op2", 3), ("c", 3), ("shape", 5), ("op3", 3), ("d", 2)]
N_IN = sum(n for _, n in GROUPS)           # 22
POS = {}
_p = 0
for _n, _s in GROUPS:
    POS[_n] = _p
    _p += _s

# four-term shapes (Catalan number 5): how the three operators group
SHAPES4 = {
    0: lambda a, o1, b, o2, c, o3, d: OPS[o3](OPS[o2](OPS[o1](a, b), c), d),   # ((ab)c)d
    1: lambda a, o1, b, o2, c, o3, d: OPS[o3](OPS[o1](a, OPS[o2](b, c)), d),   # (a(bc))d
    2: lambda a, o1, b, o2, c, o3, d: OPS[o1](a, OPS[o3](OPS[o2](b, c), d)),   # a((bc)d)
    3: lambda a, o1, b, o2, c, o3, d: OPS[o1](a, OPS[o2](b, OPS[o3](c, d))),   # a(b(cd))
    4: lambda a, o1, b, o2, c, o3, d: OPS[o2](OPS[o1](a, b), OPS[o3](c, d)),   # (ab)(cd)
}


def questions(rung):
    """Yield (inputs dict, answer, all_times). inputs is a dict group -> value."""
    if rung == "B1":
        for a, o, b in product(range(3), range(3), range(3)):
            yield dict(a=a, op1=o, b=b), OPS[o](a, b), False
    elif rung in ("B2", "B3"):
        shapes = (0,) if rung == "B2" else (0, 1)
        for a, o1, b, o2, c, s in product(range(3), range(3), range(3), range(3), range(3), shapes):
            v = OPS[o2](OPS[o1](a, b), c) if s == 0 else OPS[o1](a, OPS[o2](b, c))
            yield dict(a=a, op1=o1, b=b, op2=o2, c=c, shape=s), v, (o1 == 2 and o2 == 2)
    elif rung in ("B4", "B5"):
        shapes = (0,) if rung == "B4" else range(5)
        for a, o1, b, o2, c, o3, d, s in product(range(2), range(3), range(2), range(3), range(2), range(3), range(2), shapes):
            v = SHAPES4[s](a, o1, b, o2, c, o3, d)
            yield dict(a=a, op1=o1, b=b, op2=o2, c=c, op3=o3, d=d, shape=s), v, (o1 == 2 and o2 == 2 and o3 == 2)


RUNGS = ["B1", "B2", "B3", "B4", "B5"]


def value_range():
    vals = [v for r in RUNGS for _, v, _ in questions(r)]
    return min(vals), max(vals)


VMIN, VMAX = value_range()
VALUES = list(range(VMIN, VMAX + 1))


def encode(inp):
    x = np.zeros(N_IN)
    for g, n in GROUPS:
        if g in inp:
            x[POS[g] + inp[g]] = 1.0
    return x


def build(rung):
    """Returns dict with x (questions x inputs), y (+1/-1 answer nodes), held (bool: held back),
    times (bool), items (list of (inputs, answer))."""
    items = list(questions(rung))
    x = np.array([encode(i) for i, _, _ in items])
    y = np.array([[1.0 if v == k else -1.0 for k in VALUES] for _, v, _ in items])
    times = np.array([t for _, _, t in items])
    rng = np.random.default_rng(7)
    scatter = rng.random(len(items)) < 0.10
    held = times | scatter
    return dict(x=x, y=y, held=held, times=times, items=items)


def dump():
    out = {"inputs": GROUPS, "answer_nodes": VALUES, "rungs": {}}
    for r in RUNGS:
        b = build(r)
        out["rungs"][r] = {"questions": len(b["items"]), "held_back": int(b["held"].sum()),
                           "held_back_all_times": int(b["times"].sum()),
                           "cases": [[i, v, bool(h)] for (i, v, _), h in zip(b["items"], b["held"])]}
    (HERE / "bridge_questions.json").write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    o = dump()
    print("inputs", N_IN, "answer nodes", len(VALUES), f"({VMIN}..{VMAX})")
    for r, v in o["rungs"].items():
        print(r, "questions", v["questions"], "held back", v["held_back"], "of which all-times", v["held_back_all_times"])
