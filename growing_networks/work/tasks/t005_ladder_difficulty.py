"""t005: how hard is each rung of ladder v1 for a plain network, and does the
way the numbers are shown matter?

Arms (how each INPUT position is shown):
  one_hot    one node per possible value of that position (the least imposed:
             no value is closer to another)
  magnitude  numbers are one node scaled to -1..1; operator and shape
             positions are still one node per symbol (an operator has no size)
Output: one node per possible answer, True exactly for the answer; linear
output; right when every output node has the right sign (core evaluator).

Measures: mastered with h hidden nodes (h in 4, 8, 16, 32), steps to mastery
(one step shows every question once), min hidden. 5 seeds (the larger tasks
are slow); step size 0.1; budget 5000 steps; checked every 10 steps.

Run: python growing_networks/work/tasks/t005_ladder_difficulty.py
"""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from common import *   # noqa
import ladder_v1 as L
from swarm import protocol

EXPERIMENT_ID = "t005-ladder-v1-difficulty"
SEEDS = list(range(5))
HIDDEN = [4, 8, 16, 32, 64]
RATE, INIT, MAXS, CHECK = 0.1, 0.5, 5000, 10
TASKS = [L.EQUAL, L.LESS, L.COMPARE, L.PLUS_ONE, L.ADD_CHECK, L.ADD, L.SUB, L.MUL, L.CALC_PM, L.CALC_ALL,
         L.BRACKETS]
# which positions are numbers (shown by size in the magnitude arm) and their range
NUMERIC = {"n_equal": [8, 8], "n_less": [8, 8], "n_compare": [8, 8], "n_plus_one": [7],
           "n_add_check": [4, 4, 7], "n_add": [4, 4], "n_sub": [4, 4], "n_mul": [4, 4],
           "c_plus_minus": [4, None, 4], "c_all_ops": [4, None, 4],
           "e_brackets": [3, None, 3, None, 3, None]}
SYMBOLS = {"c_plus_minus": [None, 2, None], "c_all_ops": [None, 3, None],
           "e_brackets": [None, 3, None, 3, None, 2]}


class Rep:
    output_squash = "identity"
    version = "0.1"

    def __init__(self, task, mode):
        self.mode = mode
        self.name = mode
        sizes = NUMERIC[task.name]
        syms = SYMBOLS.get(task.name, [None] * len(sizes))
        self.spec = [("sym", s) if s else (("num", n) if mode == "magnitude" else ("sym", n))
                     for n, s in zip(sizes, syms)]
        self.width = sum(1 if k == "num" else n for k, n in self.spec)

    @property
    def key(self):
        return f"{self.name}@{self.version}"

    def inputs(self, task):
        rows = []
        for ins, _ in task.cases:
            r = []
            for (k, n), v in zip(self.spec, ins):
                if k == "num":
                    r.append(v / ((n - 1) / 2) - 1.0)
                else:
                    r += [1.0 if v == j else 0.0 for j in range(n)]
            rows.append(r)
        return np.array(rows)

    def targets(self, task):
        return np.array([[1.0 if x else -1.0 for x in o] for _, o in task.cases])

    def read(self, outputs):
        return [tuple(bool(v > 0) for v in row) for row in np.asarray(outputs)]


def main():
    arms = ["one_hot", "magnitude"]
    prediction = {"all": [
        # every rung up to the operator-in-the-question is mastered by plain descent with 32 hidden nodes
        *[{"measure": f"mastered:{t.name}:h32", "arm": a, "is": ">=", "value": 0.8, "stat": "mean"}
          for a in arms for t in TASKS if t.name != "e_brackets"],
        # brackets (486 questions) are NOT mastered within the budget at 32 hidden nodes
        {"measure": "mastered:e_brackets:h32", "arm": "one_hot", "is": "<=", "value": 0.2, "stat": "mean"},
    ]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="How many steps and how many hidden nodes does plain gradient descent need on each rung of ladder v1?",
            hypothesis="Table-like tasks (one operator, small ranges) are mastered by plain descent with 32 "
                       "hidden nodes in either representation; brackets, with 486 questions, are not within 5000 steps.",
            prediction=prediction,
            arms={"one_hot": "one node per possible value of each position",
                  "magnitude": "numbers as one scaled node, symbols one-hot"},
            tasks=[t.name for t in TASKS], representation="one_hot, magnitude", seeds=SEEDS,
            budget={"max_steps": MAXS, "hidden": HIDDEN, "rate": RATE, "init": INIT},
            command=".venv/bin/python growing_networks/work/tasks/t005_ladder_difficulty.py",
            script="growing_networks/work/tasks/t005_ladder_difficulty.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        ))
    res = {"arms": {a: {} for a in arms}}
    t0 = time.time()
    lines = []
    for a in arms:
        for t in TASKS:
            rep = Rep(t, a)
            mins = []
            for h in HIDDEN:
                st = []
                for s in SEEDS:
                    net = make_net(rep.width, h, np.random.default_rng(s), INIT, "identity", n_out=t.n_outputs)
                    st.append(train(net, t, rep, RATE, MAXS, check_every=CHECK))
                res["arms"][a][f"steps:{t.name}:h{h}"] = st
                res["arms"][a][f"mastered:{t.name}:h{h}"] = [int(v is not None) for v in st]
            lines.append(f"{a:<10}{t.name:<14}q={len(t.cases):<4}" + "  ".join(
                f"h{h}: {sum(res['arms'][a][f'mastered:{t.name}:h{h}'])}/5 med {np.median([np.inf if v is None else v for v in res['arms'][a][f'steps:{t.name}:h{h}']])}"
                for h in HIDDEN))
            print(lines[-1], round(time.time() - t0), flush=True)
    judged = protocol.judge(prediction, res)
    print("verdict:", judged["verdict"])
    (HERE / "t005_table.txt").write_text("\n".join(lines) + "\n")
    if not dry:
        protocol.report(EXPERIMENT_ID, res, notes="table t005_table.txt")


if __name__ == "__main__":
    main()
