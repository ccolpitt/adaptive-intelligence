"""t011: the smallest network for two number tasks, 'equal' (a = b) and 'one more' (b = a + 1), numbers 0..7.

Argument (written out in ladder.md and handoff-round2.md):
  * ZERO hidden nodes is impossible for both, for ANY code in which each number is shown by its own input
    nodes (the output is then alpha(a) + beta(b), a sum of one term per number). equal: the four questions
    (a,a), (b,b), (a,b), (b,a) with a != b have equal sums of terms, but the first two must be positive and
    the last two negative. one_more: (a,a+1) + (a+1,a+2) = (a,a+2) + (a+1,a+1) in the same way.
    PROVEN, no search involved.
  * ONE hidden node is enough, built by hand (below), checked in the core evaluator on all 64 questions.
    So the smallest hidden-node count is exactly 1 for both. PROVEN (lower bound by the argument, upper bound by the build).
  * Connections, magnitude code (a and b one node each): the build has 5 connections (a->h, b->h, a->out, b->out, h->out).
    Fewer cannot work with one hidden node: if the output reads neither a nor b it is a monotone function of one
    weighted sum of a and b; if it reads only one of them (say a) then for each fixed a it is monotone in b, so the set of
    b that gets 'yes' is a half-line and cannot be {a} or {a+1} for an interior a; if h reads only one number the output is
    again a sum of one term per number. Two or more hidden nodes: NOT searched; 'best found' for them.

The experiment: (1) the hand-built network, scored by the core evaluator; (2) plain training from random starts with
exactly 1 hidden node (Adam step 0.01, 6,000 steps, strengths normal(0, 0.5)), 20 seeds per task per code: how often is the smallest
network FOUND by training? Seeds 40..59 (pilot seeds 100, 101 chose the step size).
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from numtasks import MAGNITUDE, ONE_HOT, number_task  # noqa: E402
from common import evaluator  # noqa: E402
import fastnet  # noqa: E402
from swarm import protocol  # noqa: E402

EXPERIMENT_ID = "t011-smallest-number-networks"
SEEDS = list(range(40, 60))
TASKS = {"equal": lambda a, b: a == b, "one_more": lambda a, b: b == a + 1}
CODES = {"magnitude": MAGNITUDE, "one_hot": ONE_HOT}


def data(task, code):
    rows = [(a, b) for a in range(8) for b in range(8)]
    rep = CODES[code]
    x = np.array([np.concatenate([rep.table[a], rep.table[b]]) for a, b in rows])
    y = np.array([[1.0 if TASKS[task](a, b) else -1.0] for a, b in rows])
    return x, y, rep


def build_by_formula(task, code):
    """Returns (network, description). Written with plain numbers, then verified in the core."""
    unit = 1 / 3.5
    net = fastnet.Net(2, [1], 1, np.random.default_rng(0), 0.0)
    M = 60.0
    if task == "equal":
        # h = +1 when a >= b  (b - a < 0.5 steps); out = q*(b-a)*... see below
        net.W[(0, 1)][:, 0] = [M, -M]                 # M * (a - b)
        net.b[1][0] = M * 0.5 * unit                  # h = tanh(M*(a - b + 0.5 step)): +1 if a>=b, -1 if a<b
        # out = k*(a-b) + u*h + c, with d = a - b in steps (value = d*unit):
        # class h=+1 (d >= 0): out = k*unit*d + u + c: positive at d=0 and negative for d>=1 -> k<0, u+c>0
        # class h=-1 (d <= -1): out = k*unit*d - u + c: k<0 so this rises as d falls: need c - u + 7*|k|*unit < 0
        k = -1.0 / unit * 2.0                         # k*unit = -2 per step
        eps = 1.0                                     # u + c = eps (< 2 = |k unit|, so d=1 gives eps - 2 < 0)
        u = 10.0                                      # u > 7.5*... big enough; c = eps - u
        c = eps - u
        net.W[(0, 2)][:, 0] = [k, -k]                 # k*(a - b)
        net.W[(1, 2)][0, 0] = u
        net.b[2][0] = c
    else:
        # h = +1 when b - a >= 1  (b - a > 0.5 steps)
        net.W[(0, 1)][:, 0] = [-M, M]                 # M * (b - a)
        net.b[1][0] = -M * 0.5 * unit
        # class h=+1 (d = b - a >= 1): out = q*unit*d + u + c: positive at d=1, negative at d>=2 -> q<0, u + c in (|q unit|, 2|q unit|)
        # class h=-1 (d <= 0): out = q*unit*d - u + c, q<0 so it grows as d falls to -7: need c - u + 7|q unit| < 0
        q = -2.0 / unit                               # q*unit = -2 per step
        uc = 3.0                                      # |q unit| = 2 < 3 < 4
        u = 12.0                                      # c - u = 3 - 24 = -21; + 14 = -7 < 0
        c = uc - u
        net.W[(0, 2)][:, 0] = [-q, q]                 # q*(b - a)
        net.W[(1, 2)][0, 0] = u
        net.b[2][0] = c
    return net


def main():
    # prediction: the build is exact; plain training with one hidden node finds it in a minority of runs
    prediction = {"all": [
        {"measure": "built_right", "arm": "magnitude_equal", "is": ">=", "value": 64, "stat": "mean"},
        {"measure": "built_right", "arm": "magnitude_one_more", "is": ">=", "value": 64, "stat": "mean"},
        {"measure": "trained_mastered", "arm": "magnitude_equal", "is": "<=", "value": 0.5, "stat": "mean"},
        {"measure": "trained_mastered", "arm": "magnitude_one_more", "is": "<=", "value": 0.5, "stat": "mean"},
    ]}
    dry = "--dry" in sys.argv
    if not dry:
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="tasks",
            question="What is the smallest network (hidden nodes, connections) for 'equal' and 'one more' on numbers 0..7, and does plain training find it?",
            hypothesis="One hidden node is enough and necessary (proof in the file header); training from a random start finds it in at most half of the runs.",
            prediction=prediction, arms={k + "_" + t: "one hidden node" for k in CODES for t in TASKS},
            tasks=list(TASKS), representation="magnitude, one_hot", seeds=SEEDS,
            budget={"steps": 6000, "rate": 0.01, "hidden": 1},
            command=".venv/bin/python growing_networks/work/tasks/t011_smallest_number_networks.py",
            script="growing_networks/work/tasks/t011_smallest_number_networks.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        ))
    res = {"arms": {}}
    lines = []
    for task in TASKS:
        # built network (magnitude code), core-scored
        x, y, rep = data(task, "magnitude")
        net = build_by_formula(task, "magnitude")
        core = net.to_core()
        from common import tasks as core_tasks  # noqa
        nt = number_task(task, TASKS[task])
        sc = evaluator.score(core, nt, rep)
        lines.append(f"built {task} magnitude: core score {sc['correct']}/64, hidden {core.n_hidden}, connections {core.n_connections}")
        for code in CODES:
            res["arms"].setdefault(f"{code}_{task}", {"built_right": [], "trained_mastered": [], "trained_steps": []})
    for task in TASKS:
        for code in CODES:
            x, y, rep = data(task, code)
            a = res["arms"][f"{code}_{task}"]
            if code == "magnitude":
                a["built_right"] = [float(evaluator.score(build_by_formula(task, code).to_core(), number_task(task, TASKS[task]), rep)["correct"])] * len(SEEDS)
            else:
                a["built_right"] = [None] * len(SEEDS)
            for s in SEEDS:
                net = fastnet.Net(x.shape[1], [1], 1, np.random.default_rng(s), 0.5)
                st, _ = fastnet.train(net, x, y, 0.01, 6000, opt="adam", check_every=25)
                a["trained_mastered"].append(int(st is not None)); a["trained_steps"].append(st)
            lines.append(f"trained 1 hidden, {code} {task}: mastered {sum(a['trained_mastered'])}/{len(SEEDS)}, steps {a['trained_steps']}")
    for ln in lines:
        print(ln)
    res["arms"] = {k: v for k, v in res["arms"].items()}
    judged = protocol.judge(prediction, res)
    print("verdict:", judged["verdict"])
    (HERE / "t011_table.txt").write_text("\n".join(lines) + "\n")
    if not dry:
        protocol.report(EXPERIMENT_ID, res, notes="table t011_table.txt")


if __name__ == "__main__":
    main()
