"""Check script for the task bank (20261213).  Run:  python growing_networks/work/taskbank/check_bank.py

What it checks, for every task in bank.py:
  1. the questions are complete (the count equals the count worked out a second way) and none is repeated;
  2. every answer computed by `rule` equals the answer computed by `alt`, a second, independent way;
  3. the tasks that were already in the project (stock) have exactly the questions and answers of the project's own
     files (growing_networks/core/tasks.py, work/tasks/ladder_v1_questions.json, work/tasks/bridge_questions.json);
  4. no two tasks are the same task under two names (identical lists of questions and answers);
  5. every "builds on" edge holds on every question (s(q) is a question of the parent, g gives B's answer);
  6. the "builds on" map has no loop;
  7. each task can be turned into a core Task and a representation that the core scorer accepts, and an oracle
     network that outputs the right coded answers is scored as having learned every question.
It reads the project's existing files and writes only check_report.txt in this folder. Exit code 0 means all passed.
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import bank  # noqa: E402

lines, fails = [], []


def say(s=""):
    lines.append(s)
    print(s)


def fail(msg):
    fails.append(msg)
    say("FAIL: " + msg)


# --- independent question counts for the tasks that keep only some combinations of inputs
def count_valid(name):
    sp = bank.get(name)
    ranges = [range(lo, hi + 1) for _, lo, hi in sp.fields]
    n = 0
    for q in product(*ranges):
        if name == "P1":
            ok = 0 <= q[0] + q[1] <= 15
        elif name == "next_pos_pushed":
            v = q[1] + q[2]
            while v > 3:
                v -= 1
            while v < -3:
                v += 1
            ok = 0 <= q[0] + v <= 15
        elif name == "two_steps":
            p = q[0]
            ok = True
            for _ in range(2):
                p += q[1]
                ok = ok and 0 <= p <= 15
        elif name == "three_steps":
            p = q[0]
            ok = True
            for _ in range(3):
                p += q[1]
                ok = ok and 0 <= p <= 15
        else:
            raise KeyError(name)
        n += ok
    return n


VALID_TASKS = {"P1", "next_pos_pushed", "two_steps", "three_steps"}

say("=== 1 and 2: completeness, no repeats, two ways to the same answer")
for n in bank.names():
    sp = bank.get(n)
    exp = count_valid(n) if n in VALID_TASKS else int(np.prod([hi - lo + 1 for _, lo, hi in sp.fields]))
    if len(sp.questions) != exp:
        fail(f"{n}: {len(sp.questions)} questions, expected {exp}")
    if len({q for q, _ in sp.questions}) != len(sp.questions):
        fail(f"{n}: a question appears twice")
    bad = [(q, a) for q, a in sp.questions if bool(sp.alt(q)) != bool(a)] if sp.boolean else \
          [(q, a) for q, a in sp.questions if sp.alt(q) != a]
    if bad:
        fail(f"{n}: rule and alt disagree on {len(bad)} questions, first {bad[0]}")
    if len(set(a for _, a in sp.questions)) < 2:
        fail(f"{n}: the answer never changes")
    for (fn, lo, hi), vals in zip(sp.fields, zip(*[q for q, _ in sp.questions])):
        if set(vals) != set(range(lo, hi + 1)):
            fail(f"{n}: input {fn} does not take every value {lo}..{hi}")
say(f"checked {len(bank.names())} tasks, {sum(len(bank.get(n).questions) for n in bank.names())} questions in all")

say("=== 3: stock tasks against the project's own files")
sys.path.insert(0, str(ROOT / "growing_networks/work/tasks"))
core_names = {"copy": "copy", "not": "not", "and": "and", "or": "or", "same": "same", "different": "different",
              "and_then_or": "and_then_or", "or_then_and": "or_then_and"}
from growing_networks.core import tasks as core_tasks  # noqa: E402
for mine, theirs in core_names.items():
    t = core_tasks.BY_NAME[theirs]
    want = {tuple(int(v) for v in ins): bool(o[0]) for ins, o in t.cases}
    got = {q: bool(a) for q, a in bank.get(mine).questions}
    if want != got:
        fail(f"{mine}: differs from core/tasks.py")
lad = json.loads((ROOT / "growing_networks/work/tasks/ladder_v1_questions.json").read_text())
LAD_VALUES = {"n_add": range(7), "n_sub": range(-3, 4), "n_mul": range(10), "n_plus_one": range(1, 8),
              "n_compare": (-1, 0, 1), "c_plus_minus": range(-3, 7), "c_all_ops": range(-3, 10)}
for n in ["n_equal", "n_less", "n_plus_one_check", "n_compare", "n_plus_one", "n_add", "n_sub", "n_mul", "n_add_check",
          "c_plus_minus", "c_all_ops", "f_equal", "f_less"]:
    cases = lad[n]["cases"]
    if n in LAD_VALUES:
        vals = list(LAD_VALUES[n])
        want = {tuple(i): vals[[bool(x) for x in o].index(True)] for i, o in cases}
    else:
        want = {tuple(i): bool(o[0]) for i, o in cases}
    got = dict(bank.get(n).questions)
    if {k: (bool(v) if isinstance(v, bool) else v) for k, v in want.items()} != {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in got.items()}:
        fail(f"{n}: differs from ladder_v1_questions.json")
br = json.loads((ROOT / "growing_networks/work/tasks/bridge_questions.json").read_text())["rungs"]
ORDER_KEYS = {"B1": ["a", "op1", "b"], "B2": ["a", "op1", "b", "op2", "c"], "B3": ["a", "op1", "b", "op2", "c", "shape"],
              "B4": ["a", "op1", "b", "op2", "c", "op3", "d"], "B5": ["a", "op1", "b", "op2", "c", "op3", "d", "shape"]}
for n, keys in ORDER_KEYS.items():
    want = {tuple(d[k] for k in keys): v for d, v, _ in br[n]["cases"]}
    if want != dict(bank.get(n).questions):
        fail(f"{n}: differs from bridge_questions.json")
if len(bank.get("P1").questions) != 100:
    fail("P1 should have 100 questions (world_definition.md)")
say("stock tasks regenerated here match the project's files" if not fails else "see FAIL lines")

say("=== 4: no two tasks are the same task under two names")
seen = {}
for n in bank.names():
    sp = bank.get(n)
    sig = (tuple((lo, hi) for _, lo, hi in sp.fields), tuple((q, bool(a) if sp.boolean else a) for q, a in sp.questions))
    if sig in seen:
        fail(f"{n} and {seen[sig]} have identical questions and answers")
    seen[sig] = n
flips = []
for a in bank.names():
    for b in bank.names():
        if a < b and bank.get(a).boolean and bank.get(b).boolean and \
                [f[1:] for f in bank.get(a).fields] == [f[1:] for f in bank.get(b).fields]:
            if all(x[0] == y[0] and x[1] != y[1] for x, y in zip(bank.get(a).questions, bank.get(b).questions)):
                flips.append((a, b))
say("pairs that are exact opposites (different tasks, listed for information): " + (", ".join(f"{a}/{b}" for a, b in flips) or "none"))

say("=== 5: every 'builds on' edge holds on every question")
n_edges = 0
for n in bank.names():
    for e in bank.get(n).edges:
        n_edges += 1
        for p in e.parents + ([e.finisher] if e.finisher else []):
            if p not in bank.REG:
                fail(f"{n}: parent {p} is not in the bank")
    probs = bank.edge_check(n)
    for p in probs:
        fail(f"{n}: {p}")
    # a 'builds' or 'compose' edge must not be the identity; a 'special' edge must be.
    sp = bank.get(n)
    for e in sp.edges:
        if len(e.parents) == 1 and not e.finisher:
            par = bank.get(e.parents[0])
            same = all(par.lookup[e.s[0](q)] == a and par.boolean == sp.boolean for q, a in sp.questions)
            if e.kind == "special" and not same:
                fail(f"{n}: special edge to {e.parents[0]} is not the identity")
            if e.kind != "special" and same:
                fail(f"{n}: edge to {e.parents[0]} is the identity but is not marked special")
say(f"{n_edges} edges checked")

say("=== 6: the 'builds on' map has no loop")
depth = {}


def dep(n, stack=()):
    if n in stack:
        fail(f"loop through {n}")
        return 0
    if n not in depth:
        depth[n] = 1 + max([dep(p, stack + (n,)) for p in bank.builds_on(n)] or [-1]) if bank.builds_on(n) else 0
    return depth[n]


for n in bank.names():
    dep(n)
say(f"longest chain: {max(depth.values())} steps (a task with no parent is at 0)")

say("=== 7: coding for the learners, and the core scorer")
from growing_networks.core import evaluator  # noqa: E402


class Oracle:
    def __init__(self, y):
        self.y = y

    def run(self, x, silence=()):
        return self.y


for n in bank.names():
    for code in ("ordered", "onehot"):
        task, rep = bank.to_core_task(n, code)
        x, y = rep.inputs(task), rep.targets(task)
        if x.shape[0] != len(task.cases) or y.shape[0] != len(task.cases):
            fail(f"{n}: coded arrays have the wrong number of rows")
        if not evaluator.score(Oracle(y), task, rep)["mastered"]:
            fail(f"{n}: oracle not scored as mastered ({code})")
        if len({tuple(r) for r in x}) != len(x):
            fail(f"{n}: two questions share the same coded input ({code})")
say("every task converts, and an oracle that outputs the coded right answers is scored as having learned it")

say()
say(f"RESULT: {'ALL CHECKS PASSED' if not fails else str(len(fails)) + ' FAILURES'}")
(HERE / "check_report.txt").write_text("\n".join(lines) + "\n")
sys.exit(1 if fails else 0)
